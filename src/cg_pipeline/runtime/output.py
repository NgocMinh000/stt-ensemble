from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def timestamp(seconds: float, separator: str = ".") -> str:
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{millis:03}"


def output_paths(source: Path, output_dir: Path) -> list[Path]:
    # Keep the input extension so a.wav and a.mp3 do not collide.
    return [output_dir / f"{source.name}.{suffix}" for suffix in ("json", "txt", "srt")]


def segment_text(segment: dict) -> str:
    text = f"{segment['speaker']}: {segment['text']}" if "speaker" in segment else segment["text"]
    return f"[CẦN KIỂM TRA] {text}" if segment.get("status") == "needs_review" else text


def write_result(result: dict, source: Path, output_dir: Path, overwrite: bool) -> list[Path]:
    paths = output_paths(source, output_dir)
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("Output đã tồn tại; dùng --overwrite nếu muốn ghi đè.")
    segments = result["segments"]
    plain = "\n".join(
        f"[{timestamp(s['start'])} --> {timestamp(s['end'])}] {segment_text(s)}" for s in segments
    )
    # Empty ASR segments stay in JSON/TXT for review; no blank subtitle cue.
    captions = [s for s in segments if s["text"]]
    srt = "\n\n".join(
        f"{i}\n{timestamp(s['start'], ',')} --> {timestamp(s['end'], ',')}\n{segment_text(s)}"
        for i, s in enumerate(captions, 1)
    )
    contents = [json.dumps(result, ensure_ascii=False, indent=2), plain, srt]
    output_dir.mkdir(parents=True, exist_ok=True)
    for path, content in zip(paths, contents, strict=True):
        fd, temporary = tempfile.mkstemp(prefix=".stt-", dir=output_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content + ("\n" if content else ""))
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return paths
