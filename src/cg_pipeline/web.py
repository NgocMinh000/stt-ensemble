"""Local audio review UI. Inference runs in isolated, serialized subprocesses."""

from __future__ import annotations

import argparse
import asyncio
import mimetypes
import os
import subprocess
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from rapidfuzz.distance import Levenshtein

from .io_utils import read_json, write_json
from .runtime.audio import AUDIO_SUFFIXES
from .stages.text import normalize
from .web_store import ExperimentStore

# Per-segment candidates shown beside the final text, on the same Pyannote boundaries.
CANDIDATES = [
    ("Gipformer 8s", "gipformer/continuous-speaker-8s.json"),
    ("Cohere 8s", "cohere/continuous-speaker-8s.json"),
]
# Fixed 20 s windows do not share those boundaries: its words are placed on the Gipformer 8s
# segments by text alignment, as fusion does for the final text (approximate at the edges).
WINDOWED = ("Gipformer 20s", "gipformer/gipformer-20s-modified_beam_search.json")


def align_to_segments(words: list[str], anchors: list[list[str]]) -> list[list[str]]:
    """Distribute words over the anchor segments by aligning them to the anchors' words."""
    reference = [word for anchor in anchors for word in anchor]
    owners = [index for index, anchor in enumerate(anchors) for _ in anchor]
    assigned = [[] for _ in anchors]
    if not owners:
        return assigned
    for edit in Levenshtein.opcodes(reference, words):
        if edit.tag == "delete":
            continue
        length = edit.dest_end - edit.dest_start
        for offset, word in enumerate(words[edit.dest_start : edit.dest_end]):
            if edit.tag == "insert":
                owner = owners[max(0, edit.src_start - 1)]
            else:
                span = edit.src_end - edit.src_start
                owner = owners[edit.src_start + min(span - 1, offset * span // max(1, length))]
            assigned[owner].append(word)
    return assigned


def attach_candidates(pipeline: Path, segments: list[dict]) -> None:
    """Add each candidate's words with how many other candidates disagree with each word."""
    by_span = []
    for _, name in CANDIDATES:
        document = read_json(pipeline / name)
        if document is None:
            return
        by_span.append(
            {
                (round(s["start"], 3), round(s["end"], 3)): normalize(s["text"]).split()
                for s in document["segments"]
            }
        )
    labels = [label for label, _ in CANDIDATES]
    windowed = read_json(pipeline / WINDOWED[1])
    if windowed is not None:
        keys = list(by_span[0])
        words = normalize(" ".join(s["text"] for s in windowed["segments"])).split()
        placed = align_to_segments(words, [by_span[0][key] for key in keys])
        by_span.append(dict(zip(keys, placed, strict=True)))
        labels.append(WINDOWED[0])
    for segment in segments:
        key = (round(segment["start"], 3), round(segment["end"], 3))
        if not all(key in spans for spans in by_span):
            continue
        words = [spans[key] for spans in by_span]
        disagree = [[0] * len(w) for w in words]
        for i, mine in enumerate(words):
            for j, other in enumerate(words):
                if i == j:
                    continue
                matched = [False] * len(mine)
                for edit in Levenshtein.opcodes(mine, other):
                    if edit.tag == "equal":
                        matched[edit.src_start : edit.src_end] = [True] * (
                            edit.src_end - edit.src_start
                        )
                for k, ok in enumerate(matched):
                    disagree[i][k] += not ok
        segment["candidates"] = [
            {"label": label, "words": [[w, d] for w, d in zip(ws, ds, strict=True)]}
            for label, ws, ds in zip(labels, words, disagree, strict=True)
        ]


class RunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    file_id: str
    name: str = Field(default="", max_length=80)
    pipeline: Literal["cohere-gipformer"] = "cohere-gipformer"


class ReviewRequest(BaseModel):
    decision: Literal["unreviewed", "ok", "issue"]
    note: str = Field(default="", max_length=2000)


def create_app(root: Path | None = None, *, execute_jobs: bool = True) -> FastAPI:
    store = ExperimentStore(root or Path.cwd(), execute=execute_jobs)
    media_lock = threading.RLock()

    @asynccontextmanager
    async def lifespan(app):
        yield
        store.close()

    app = FastAPI(title="Âm bản — kiểm thử STT", lifespan=lifespan)
    app.state.store = store
    static = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static), name="static")

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if (
            request.method not in ("GET", "HEAD", "OPTIONS")
            and origin
            and origin != str(request.base_url).rstrip("/")
        ):
            return JSONResponse({"detail": "Yêu cầu phải đến từ chính web này."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(FileNotFoundError)
    async def missing(request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/")
    def index():
        return FileResponse(static / "index.html")

    @app.get("/api/status")
    def status():
        probe = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            if __import__("shutil").which("nvidia-smi")
            else None
        )
        return {
            "gpu": probe.stdout.strip() if probe and probe.returncode == 0 else None,
            "models_ready": (store.root / "models/manifest.json").is_file(),
            "input_directory": str(store.root / "input"),
        }

    @app.get("/api/files")
    def files():
        return store.files()

    @app.post("/api/files", status_code=201)
    async def upload(file: Annotated[UploadFile, File()]):
        name = (file.filename or "").replace("\\", "/").split("/")[-1].strip()
        if not name or Path(name).suffix.lower() not in AUDIO_SUFFIXES:
            raise ValueError("Định dạng audio không được hỗ trợ.")
        target = store.root / "input" / name
        if target.exists():
            target = target.with_name(f"{target.stem}-{uuid.uuid4().hex[:6]}{target.suffix}")
        temporary = target.with_name(f".upload-{uuid.uuid4().hex}")
        size = 0
        try:
            with temporary.open("wb") as stream:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > 512 * 1024 * 1024:
                        raise HTTPException(413, "File tối đa 512 MB.")
                    stream.write(chunk)
            probe = await asyncio.to_thread(
                subprocess.run,
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "a:0",
                    "-show_entries",
                    "stream=codec_type",
                    "-of",
                    "csv=p=0",
                    str(temporary),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if probe.returncode or "audio" not in probe.stdout:
                raise ValueError("File không chứa audio đọc được bằng FFmpeg.")
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
            await file.close()
        return next(item for item in store.files() if item["name"] == target.name)

    @app.get("/api/runs")
    def runs():
        return store.list_runs()

    @app.post("/api/runs", status_code=201)
    def create_run(request: RunRequest):
        config = {
            "pipeline": "cohere-gipformer",
            "preset": "pyannote-no-qwen",
            "speakers": "1-5 (Pyannote estimate)",
        }
        with store.lock:
            return store.create(request.file_id, config, request.name)

    @app.get("/api/runs/{run_id}")
    def run(run_id: str):
        return store.state(run_id)

    @app.post("/api/runs/{run_id}/cancel")
    def cancel(run_id: str):
        return store.cancel(run_id)

    def result_path(run_id):
        path = store.folder(run_id) / "result.json"
        if not path.exists():
            raise HTTPException(409, "Lần chạy chưa có kết quả.")
        return path

    def normalized(run_id):
        state = store.state(run_id)
        path = store.data / "audio" / f"{state['source_sha256']}.wav"
        with media_lock:
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                temporary = path.with_suffix(".tmp.wav")
                process = subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(store.source(run_id)),
                        "-map",
                        "0:a:0",
                        "-vn",
                        "-ac",
                        "1",
                        "-ar",
                        "16000",
                        "-c:a",
                        "pcm_f32le",
                        str(temporary),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if process.returncode:
                    raise ValueError("Không giải mã được audio để nghe kiểm thử.")
                os.replace(temporary, path)
        return path

    @app.get("/api/runs/{run_id}/result")
    def result(run_id: str):
        result = read_json(result_path(run_id))
        cache = store.folder(run_id) / "waveforms.json"
        with media_lock:
            peaks = read_json(cache)
            if peaks is None:
                audio, rate = sf.read(normalized(run_id), dtype="float32")
                peaks = []
                for segment in result["segments"]:
                    clip = audio[round(segment["start"] * rate) : round(segment["end"] * rate)]
                    peaks.append(
                        [
                            round(float(np.max(np.abs(part))), 4) if len(part) else 0
                            for part in np.array_split(clip, 100)
                        ]
                    )
                write_json(cache, peaks)
        for segment, waveform in zip(result["segments"], peaks, strict=True):
            segment["waveform"] = waveform
        attach_candidates(store.folder(run_id) / "pipeline", result["segments"])
        return result

    @app.get("/api/runs/{run_id}/audio")
    def source_audio(run_id: str):
        path = store.source(run_id)
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "audio/mp4")

    @app.get("/api/runs/{run_id}/clips/{index}.wav")
    def clip(run_id: str, index: int):
        segments = read_json(result_path(run_id))["segments"]
        if index < 0 or index >= len(segments):
            raise HTTPException(404, "Không có đoạn audio này.")
        target = store.folder(run_id) / "clips" / f"{index}.wav"
        with media_lock:
            if not target.exists():
                segment = segments[index]
                with sf.SoundFile(normalized(run_id)) as source:
                    start = min(len(source), max(0, round(segment["start"] * source.samplerate)))
                    end = min(len(source), round(segment["end"] * source.samplerate))
                    source.seek(start)
                    samples = source.read(max(0, end - start), dtype="float32")
                target.parent.mkdir(exist_ok=True)
                sf.write(target, samples, 16000, subtype="PCM_16")
        return FileResponse(target, media_type="audio/wav")

    @app.get("/api/runs/{run_id}/download/{format}")
    def download(run_id: str, format: Literal["json", "txt", "srt"]):
        path = store.folder(run_id) / f"result.{format}"
        if not path.exists():
            raise HTTPException(404, "Chưa có file kết quả này.")
        return FileResponse(path, filename=f"{store.state(run_id)['source_name']}.{format}")

    @app.get("/api/runs/{run_id}/reviews")
    def reviews(run_id: str):
        return read_json(store.folder(run_id) / "reviews.json", {})

    @app.put("/api/runs/{run_id}/reviews/{index}")
    def review(run_id: str, index: int, request: ReviewRequest):
        segments = read_json(result_path(run_id))["segments"]
        if not 0 <= index < len(segments):
            raise HTTPException(404, "Không có đoạn này.")
        with store.lock:
            path = store.folder(run_id) / "reviews.json"
            data = read_json(path, {})
            data[str(index)] = request.model_dump()
            write_json(path, data)
        return data[str(index)]

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Âm bản — web kiểm thử STT cục bộ")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    args = parser.parse_args()
    uvicorn.run(create_app(args.workspace), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
