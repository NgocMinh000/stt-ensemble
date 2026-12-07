"""Reference-free transcript consensus on identical audio windows."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from rapidfuzz.distance import Levenshtein
from text import normalize

from cg_pipeline.runtime.output import write_result


def consensus(texts, *, align_gaps=False, longest_anchor=False):
    """Vote at anchor word positions and insertion gaps. Ties keep the anchor."""
    sequences = [normalize(text).split() for text in texts]
    if longest_anchor:
        longest = max(range(len(sequences)), key=lambda i: len(sequences[i]))
        sequences.insert(0, sequences.pop(longest))
    anchor = sequences[0]
    words = [[word] for word in anchor]
    gaps = [[()] for _ in range(len(anchor) + 1)]
    for sequence in sequences[1:]:
        mapped = [None] * len(anchor)
        inserted = [[] for _ in range(len(anchor) + 1)]
        for op in Levenshtein.opcodes(anchor, sequence):
            if op.tag in {"equal", "replace"}:
                a = anchor[op.src_start : op.src_end]
                b = sequence[op.dest_start : op.dest_end]
                for i in range(min(len(a), len(b))):
                    mapped[op.src_start + i] = b[i]
                if len(b) > len(a):
                    inserted[op.src_end].extend(b[len(a) :])
            elif op.tag == "insert":
                inserted[op.src_start].extend(sequence[op.dest_start : op.dest_end])
        for i, value in enumerate(mapped):
            words[i].append(value)
        for i, value in enumerate(inserted):
            gaps[i].append(tuple(value))
    voted = []
    for i in range(len(anchor) + 1):
        if align_gaps and any(gaps[i]):
            # Different hypotheses can agree on words inside a longer insertion
            # without agreeing on the entire phrase. Align those words as well.
            voted.extend(
                consensus(
                    [" ".join(gap) for gap in gaps[i]],
                    align_gaps=True,
                    longest_anchor=True,
                ).split()
            )
        else:
            voted.extend(Counter(gaps[i]).most_common(1)[0][0])
        if i < len(anchor):
            word = Counter(words[i]).most_common(1)[0][0]
            if word is not None:
                voted.append(word)
    return " ".join(voted)


def medoid(texts):
    sequences = [normalize(text).split() for text in texts]
    distances = [
        sum(Levenshtein.distance(a, b) / max(len(a), len(b), 1) for b in sequences)
        for a in sequences
    ]
    return texts[min(range(len(texts)), key=lambda i: distances[i])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--method", choices=["medoid"], default="medoid")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    sources = [json.loads(p.read_text()) for p in args.inputs]
    first = sources[0]
    spans = [(s["start"], s["end"]) for s in first["segments"]]
    for source in sources[1:]:
        if source["source_sha256"] != first["source_sha256"] or spans != [
            (s["start"], s["end"]) for s in source["segments"]
        ]:
            raise ValueError("Consensus requires identical source and boundaries")
    segments = []
    for i, (start, end) in enumerate(spans):
        candidates = [source["segments"][i] for source in sources]
        good = [s for s in candidates if s.get("status") != "needs_review"]
        texts = [s["text"] for s in (good or candidates)]
        text = medoid(texts)
        segments.append(
            {
                "start": start,
                "end": end,
                "text": text,
                "candidate_texts": texts,
                "status": "completed" if good else "needs_review",
            }
        )
        if "speaker" in candidates[0]:
            segments[-1]["speaker"] = candidates[0]["speaker"]
    result = {
        "segments": segments,
        "source_sha256": first["source_sha256"],
        "duration": first["duration"],
        "method": args.method,
        "inputs": [str(p) for p in args.inputs],
        "reference_used_for_inference": False,
        "seconds": sum(s.get("seconds", 0) for s in sources),
        "status": "completed"
        if all(s["status"] == "completed" for s in segments)
        else "incomplete",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if "segmentation_plan" in first:
        result["segmentation_plan"] = first["segmentation_plan"]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    write_result(
        result, Path(args.output.stem), args.output.parent / "transcripts", overwrite=False
    )


if __name__ == "__main__":
    main()
