"""Speaker turns keep their full duration; ASR handles native long-form chunking."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from .audio import SAMPLE_RATE


def detect_speakers(
    audio: np.ndarray,
    model_dir: Path,
    device: str,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> dict:
    import torch
    from pyannote.audio import Pipeline

    if not (model_dir / "config.yaml").is_file():
        raise RuntimeError("Chưa có diarization weights. Chạy: vi-stt download --diarize")
    diarizer = Pipeline.from_pretrained(model_dir)
    if diarizer is None:
        raise RuntimeError("Không load được pyannote diarization.")
    diarizer.to(torch.device(device))
    with torch.inference_mode():
        output = diarizer(
            {"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": SAMPLE_RATE},
            **{
                key: value
                for key, value in {
                    "num_speakers": num_speakers,
                    "min_speakers": min_speakers,
                    "max_speakers": max_speakers,
                }.items()
                if value is not None
            },
        )
    result = {}
    for key in ("speaker_diarization", "exclusive_speaker_diarization"):
        annotation = getattr(output, key)
        result[key] = [
            {"start": float(turn.start), "end": float(turn.end), "speaker": str(speaker)}
            for turn, _, speaker in annotation.itertracks(yield_label=True)
        ]
    del output, diarizer
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return result
