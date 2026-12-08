"""Derive hybrid ASR experiments from audio/Pyannote only, never reference text."""

import argparse
import itertools
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from plans import load_speech

from cg_pipeline.runtime.audio import SAMPLE_RATE, plan_segments
from cg_pipeline.runtime.models import local_models

# Pyannote estimates the speaker count within this range. Unbounded estimates were unstable
# (18 speakers on one test file); a fixed count invented speaker changes on a monologue.
MIN_SPEAKERS, MAX_SPEAKERS = 1, 5
# faster-whisper VadOptions defaults: a region ends only after 2 s of silence and is padded
# by 400 ms on each side; no region is dropped for being short.
MIN_SILENCE_SECONDS = 2.0
PAD_SECONDS = 0.4
# A region is dropped only if even its loudest 25 ms frame is below this level. Speech regions
# in the test audio peak at -6..-18 dB; a Pyannote turn past the end of a recording peaked at
# -54 dB and Gipformer turned it into a filler word.
SILENT_PEAK_DB = -45.0


def peak_db(clip):
    frames = clip[: len(clip) // 400 * 400].reshape(-1, 400)
    if not len(frames):
        return -120.0
    return float(20 * np.log10(np.sqrt((frames**2).mean(axis=1)).max() + 1e-9))


def speech_regions(turns, audio):
    """Pyannote speech turns as padded regions (sample indices); silence >= 2 s separates them."""
    merged = []
    for turn in sorted(turns, key=lambda turn: turn["start"]):
        if merged and turn["start"] - merged[-1][1] < MIN_SILENCE_SECONDS:
            merged[-1][1] = max(merged[-1][1], turn["end"])
        else:
            merged.append([turn["start"], turn["end"]])
    regions = []
    for start, end in merged:
        left = max(0, round((start - PAD_SECONDS) * SAMPLE_RATE))
        right = min(len(audio), round((end + PAD_SECONDS) * SAMPLE_RATE))
        if left < right and peak_db(audio[left:right]) >= SILENT_PEAK_DB:
            regions.append((left, right))
    return regions


def continuous_spans(audio, turns, window, regions):
    """Split each speech region, preferring speaker changes near each window end.

    Every sample inside a speech region is kept; audio between regions (silence) is not
    planned, so no model ever decodes a stretch without speech.
    """
    boundaries = sorted(
        {
            round((left["end"] + right["start"]) / 2 * SAMPLE_RATE)
            for left, right in itertools.pairwise(turns)
            if left["speaker"] != right["speaker"]
        }
    )
    result = []
    limit = int(window * SAMPLE_RATE)
    for start, stop in regions:
        while stop - start > limit:
            candidates = [
                point for point in boundaries if start + int(limit * 0.6) <= point <= start + limit
            ]
            if candidates:
                end = max(candidates)
            else:
                end = plan_segments(
                    audio, [(start / SAMPLE_RATE, stop / SAMPLE_RATE)], window, padding=0
                )[0][1]
            result.append((start, end))
            start = end
        result.append((start, stop))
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
    print(
        f"Running Pyannote diarization ({MIN_SPEAKERS}-{MAX_SPEAKERS} speakers, estimated)",
        flush=True,
    )
    cache_path = args.output / "pyannote.json"
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())
        assert cache["source_sha256"] == manifest["source_sha256"]
    else:
        cache = {
            "source_sha256": manifest["source_sha256"],
            "models": models,
            "speaker_range": [MIN_SPEAKERS, MAX_SPEAKERS],
            "diarization": detect_speakers(
                audio, pyannote, "cuda", min_speakers=MIN_SPEAKERS, max_speakers=MAX_SPEAKERS
            ),
        }
        cache_path.write_text(json.dumps(cache, indent=2) + "\n")
    turns = cache["diarization"]["exclusive_speaker_diarization"]
    # ASR models invent text on audio without speech (Cohere whole sentences, Gipformer
    # short fillers), so no model is given a stretch where Pyannote hears nobody.
    regions = speech_regions(cache["diarization"]["speaker_diarization"], audio)
    if not regions:
        raise ValueError("Pyannote found no speech")
    speech_path = args.output / "speech.json"
    speech_path.write_text(
        json.dumps(
            {
                "source_sha256": manifest["source_sha256"],
                "method": "pyannote speech turns, merged across < 2 s silence, 0.4 s padding, "
                "regions with peak below -45 dB dropped",
                "regions": regions,
            },
            indent=2,
        )
        + "\n"
    )
    load_speech(speech_path, args.audio_dir)
    plans = {}
    # 8 s: Cohere omitted leading words on 12 s segments far more often than on 8 s ones.
    spans = continuous_spans(audio, turns, 8, regions)
    plans["continuous-speaker-8s"] = {
        "spans": spans,
        "window": 8,
        "basis": "pyannote speaker changes inside pyannote speech regions",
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
