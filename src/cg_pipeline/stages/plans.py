"""Shared, reference-free audio boundaries for cross-model experiments."""

import json
import re
from pathlib import Path

import soundfile as sf


def load_plans(path: Path | None, audio_dir: Path):
    if path is None:
        return {}
    document = json.loads(path.read_text())
    manifest = json.loads((audio_dir / "manifest.json").read_text())
    info = sf.info(audio_dir / "original.wav")
    if document["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Plan belongs to different audio")
    if document.get("reference_used_for_planning") is not False:
        raise ValueError("Plan must explicitly exclude reference text")
    plans = document["plans"]
    for name, plan in plans.items():
        if not re.fullmatch(r"[a-z0-9-]+", name) or not plan["spans"]:
            raise ValueError("Invalid plan name or empty plan")
        previous = 0
        for start, end in plan["spans"]:
            if not (
                isinstance(start, int)
                and isinstance(end, int)
                and previous <= start < end <= info.frames
            ):
                raise ValueError("Invalid or overlapping sample boundaries")
            previous = end
        if "speakers" in plan and len(plan["speakers"]) != len(plan["spans"]):
            raise ValueError("Missing speaker labels")
    return plans


def attach_plan(result, plan):
    result["segmentation_plan"] = {key: value for key, value in plan.items() if key != "spans"}
    for segment, speaker in zip(result["segments"], plan.get("speakers", [])):
        if speaker is not None:
            segment["speaker"] = speaker


def load_speech(path: Path, audio_dir: Path):
    """Speech regions (sample indices) derived from Pyannote; recognition stays inside them."""
    document = json.loads(path.read_text())
    manifest = json.loads((audio_dir / "manifest.json").read_text())
    if document["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Speech regions belong to different audio")
    regions = [tuple(region) for region in document["regions"]]
    frames = sf.info(audio_dir / "original.wav").frames
    previous = 0
    for start, end in regions:
        if not (
            isinstance(start, int) and isinstance(end, int) and previous <= start < end <= frames
        ):
            raise ValueError("Invalid or overlapping speech regions")
        previous = end
    if not regions:
        raise ValueError("No speech regions")
    return regions
