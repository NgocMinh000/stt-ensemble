"""Derive hybrid ASR experiments from audio/Pyannote only, never reference text."""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from cg_pipeline.runtime.audio import SAMPLE_RATE, plan_segments
from cg_pipeline.runtime.models import local_models


def continuous_spans(audio, turns, window):
    """Prefer speaker changes near each window end, preserving every sample."""
    boundaries = sorted(
        {
            round((left["end"] + right["start"]) / 2 * SAMPLE_RATE)
            for left, right in itertools.pairwise(turns)
            if left["speaker"] != right["speaker"]
        }
    )
    result, start = [], 0
    limit = int(window * SAMPLE_RATE)
    while len(audio) - start > limit:
        candidates = [
            point for point in boundaries if start + int(limit * 0.6) <= point <= start + limit
        ]
        if candidates:
            end = max(candidates)
        else:
            end = plan_segments(
                audio, [(start / SAMPLE_RATE, len(audio) / SAMPLE_RATE)], window, padding=0
            )[0][1]
        result.append((start, end))
        start = end
    result.append((start, len(audio)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / "plans.json"
    if destination.exists():
        parser.error("Plans already exist")
    manifest = json.loads((args.audio_dir / "manifest.json").read_text())
    audio, rate = sf.read(args.audio_dir / "original.wav", dtype="float32")
    assert rate == SAMPLE_RATE
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    import torch

    from cg_pipeline.runtime.speakers import detect_speakers

    torch.manual_seed(0)
    _, pyannote, models = local_models(Path(os.environ["CG_MODELS_DIR"]))
    print("Running Pyannote three-speaker diarization", flush=True)
    cache_path = args.output / "pyannote.json"
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        assert cache["source_sha256"] == manifest["source_sha256"]
    else:
        cache = {
            "source_sha256": manifest["source_sha256"],
            "models": models,
            "diarization": detect_speakers(audio, pyannote, "cuda", num_speakers=3),
        }
        cache_path.write_text(json.dumps(cache, indent=2) + "\n")
    turns = cache["diarization"]["exclusive_speaker_diarization"]
    plans = {}
    # 8 s: Cohere omitted leading words on 12 s segments far more often than on 8 s ones.
    spans = continuous_spans(audio, turns, 8)
    plans["continuous-speaker-8s"] = {
        "spans": spans,
        "window": 8,
        "basis": "pyannote speaker changes with complete audio coverage",
    }
    for plan in plans.values():
        lengths = np.array([end - start for start, end in plan["spans"]]) / rate
        plan["coverage_seconds"] = float(lengths.sum())
        plan["segment_count"] = len(lengths)
        plan["shortest_seconds"] = float(lengths.min())
        plan["longest_seconds"] = float(lengths.max())
    result = {
        "source_sha256": manifest["source_sha256"],
        "sample_rate": rate,
        "reference_used_for_planning": False,
        "plans": plans,
    }
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {k: v for k, v in p.items() if k not in {"spans", "speakers"}}
                for name, p in plans.items()
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
