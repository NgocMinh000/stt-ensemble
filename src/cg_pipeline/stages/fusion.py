"""Reference-free text consensus across different segmentation plans.

Output timestamps inherit an explicit anchor transcript through text alignment.
They are approximate segment timings, not acoustic word alignment.
"""

import argparse
import json
from pathlib import Path

from consensus import consensus
from rapidfuzz.distance import Levenshtein
from text import normalize, transcript

from cg_pipeline.runtime.output import write_result


def assign_to_anchor(text, anchor_segments):
    words, owners = [], []
    for index, segment in enumerate(anchor_segments):
        segment_words = normalize(segment["text"]).split()
        words.extend(segment_words)
        owners.extend([index] * len(segment_words))
    if not words:
        raise ValueError("Timing anchor has no text")
    voted = normalize(text).split()
    assigned = [[] for _ in anchor_segments]
    for edit in Levenshtein.opcodes(words, voted):
        if edit.tag == "delete":
            continue
        length = edit.dest_end - edit.dest_start
        for offset, word in enumerate(voted[edit.dest_start : edit.dest_end]):
            if edit.tag == "insert":
                owner = owners[max(0, edit.src_start - 1)]
            else:
                position = edit.src_start + min(
                    edit.src_end - edit.src_start - 1,
                    offset * (edit.src_end - edit.src_start) // max(1, length),
                )
                owner = owners[position]
            assigned[owner].append(word)
    assert [word for segment in assigned for word in segment] == voted
    return [
        {
            "start": anchor["start"],
            "end": anchor["end"],
            "text": " ".join(words),
            "status": "completed",
        }
        for anchor, words in zip(anchor_segments, assigned, strict=True)
    ]


def fill_unresolved(source, filler, path):
    """Replace needs_review segments with the filler's text for the same audio span.

    Recovery leaves an unresolved span empty; voting needs every candidate to cover the
    whole audio, so the other model's transcript of exactly that span stands in.
    """
    if filler["status"] != "completed":
        raise ValueError("Fill transcript must be complete")
    spans = {(round(s["start"], 6), round(s["end"], 6)): s for s in filler["segments"]}
    filled = []
    for segment in source["segments"]:
        if segment["status"] != "needs_review":
            continue
        key = (round(segment["start"], 6), round(segment["end"], 6))
        if key not in spans:
            raise ValueError(f"No fill segment with boundaries {key} for {path}")
        filled.append(
            {
                "input": str(path),
                "start": segment["start"],
                "end": segment["end"],
                "original_text": segment["text"],
                "text": spans[key]["text"],
            }
        )
        segment.update(text=spans[key]["text"], status="completed", filled=True)
    source["status"] = "completed"
    return filled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument(
        "--fill-unresolved",
        type=Path,
        help="Complete transcript on the same boundaries; its text replaces input "
        "segments marked needs_review instead of failing the whole vote",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    sources = [json.loads(path.read_text()) for path in args.inputs]
    anchor = json.loads(args.anchor.read_text())
    filler = json.loads(args.fill_unresolved.read_text()) if args.fill_unresolved else None
    filled = []
    for path, source in zip(args.inputs, sources, strict=True):
        if source["status"] == "completed" or filler is None:
            continue
        filled.extend(fill_unresolved(source, filler, path))
    for source in sources + [anchor] + ([filler] if filler else []):
        if source.get("source_sha256") != anchor["source_sha256"]:
            raise ValueError("Source audio differs")
        if source.get("reference_used_for_inference") is not False:
            raise ValueError("Only independent ASR transcripts allowed")
        if source["status"] != "completed":
            raise ValueError("Global voting requires complete candidate outputs")
    texts = [transcript(source["segments"], hypothesis=True) for source in sources]
    text = consensus(texts, align_gaps=True, longest_anchor=True)
    result = {
        "source_sha256": anchor["source_sha256"],
        "duration": anchor["duration"],
        "reference_used_for_inference": False,
        "status": "completed",
        "inputs": list(map(str, args.inputs)),
        "timing_anchor": str(args.anchor),
        "timestamp_method": "approximate text alignment to anchor audio segments, not forced alignment",
        "method": "global-vote-longest",
        "segments": assign_to_anchor(text, anchor["segments"]),
        "filled_from": str(args.fill_unresolved) if filled else None,
        "filled_segments": filled,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    write_result(
        result, Path(args.output.stem), args.output.parent / "transcripts", overwrite=False
    )


if __name__ == "__main__":
    main()
