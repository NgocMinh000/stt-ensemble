"""Audio conversion preserves the timeline; silence is never concatenated away."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
AUDIO_SUFFIXES = {
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".opus",
    ".aac",
    ".wma",
    ".aiff",
    ".aif",
    ".webm",
}


def decode_audio(source: Path, destination: Path) -> np.ndarray:
    import soundfile as sf

    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source.resolve()),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_f32le",
        str(destination),
    ]
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"FFmpeg không đọc được audio: {result.stderr.strip()}")
    audio, rate = sf.read(destination, dtype="float32")
    if rate != SAMPLE_RATE or audio.ndim != 1 or not len(audio):
        raise ValueError("Audio phải có dữ liệu sau khi chuyển về mono 16 kHz.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio có mẫu NaN/Inf.")
    return audio


def plan_segments(
    audio: np.ndarray,
    speech: list[tuple[float, float]],
    max_seconds: float = 28.0,
    padding: float = 0.15,
) -> list[tuple[int, int]]:
    """Pad/union speech intervals, split long speech at low-energy points.

    Returns absolute sample indices. No speech span is filtered for being short.
    The quiet-point search is a heuristic, not word alignment.
    """
    if not 5 <= max_seconds <= 30:
        raise ValueError("max_seconds phải trong [5, 30].")
    if not 0 <= padding <= 1:
        raise ValueError("padding phải trong [0, 1].")
    spans: list[tuple[int, int]] = []
    for start, end in sorted(speech):
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("Khoảng thời gian VAD không hợp lệ.")
        left = max(0, int(np.floor((start - padding) * SAMPLE_RATE)))
        right = min(len(audio), int(np.ceil((end + padding) * SAMPLE_RATE)))
        if right <= left:
            continue
        if spans and left <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(right, spans[-1][1]))
        else:
            spans.append((left, right))
    limit = int(max_seconds * SAMPLE_RATE)
    search = min(5 * SAMPLE_RATE, limit // 3)
    window = int(0.05 * SAMPLE_RATE)
    chunks = []
    for left, right in spans:
        while right - left > limit:
            stop = left + limit
            candidates = range(stop - search, stop - window + 1, window)
            quiet = min(candidates, key=lambda i: float(np.mean(audio[i : i + window] ** 2)))
            split = quiet + window // 2
            chunks.append((left, split))
            left = split
        chunks.append((left, right))
    return chunks
