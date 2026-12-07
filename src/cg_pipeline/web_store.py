"""Persistent local experiments, one inference worker at a time, immutable audio sources."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from .io_utils import read_json, write_json
from .runtime.audio import AUDIO_SUFFIXES


def now() -> str:
    return datetime.now(UTC).isoformat()


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ExperimentStore:
    def __init__(self, root: Path, execute: bool = True):
        self.root = root.resolve()
        self.data = self.root / ".web-data"
        self.runs = self.data / "runs"
        self.runs.mkdir(parents=True, exist_ok=True)
        (self.root / "input").mkdir(exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-job")
        self.execute = execute
        self.lock = threading.RLock()
        self.processes = {}
        self.file_cache = {}
        for path in self.runs.glob("*/state.json"):
            state = read_json(path)
            if state["status"] in ("running", "queued"):
                state.update(
                    status="interrupted",
                    error="Web đã khởi động lại. Bạn có thể chạy lại cấu hình này.",
                )
                write_json(path, state)

    def folder(self, run_id: str) -> Path:
        if not re.fullmatch(r"[a-z0-9-]{1,80}", run_id):
            raise FileNotFoundError("Không có lần chạy này.")
        directory = self.runs / run_id
        if not (directory / "state.json").is_file():
            raise FileNotFoundError("Không có lần chạy này.")
        return directory

    def state(self, run_id: str) -> dict:
        directory = self.folder(run_id)
        state = read_json(directory / "state.json")
        state["progress"] = read_json(directory / "progress.json", {})
        return state

    def update(self, run_id: str, **changes) -> dict:
        with self.lock:
            path = self.folder(run_id) / "state.json"
            state = read_json(path)
            state.update(changes)
            write_json(path, state)
            return state

    def files(self) -> list[dict]:
        result = []
        directory = self.root / "input"
        for path in sorted(directory.iterdir()):
            if not path.is_file() or path.suffix.lower() not in AUDIO_SUFFIXES:
                continue
            if not path.resolve().is_relative_to(directory.resolve()):
                continue
            stat = path.stat()
            key = (path.name, stat.st_size, stat.st_mtime_ns)
            if key not in self.file_cache:
                probe = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "json",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                    stdin=subprocess.DEVNULL,
                )
                try:
                    duration = float(json.loads(probe.stdout)["format"]["duration"])
                except (ValueError, KeyError):
                    duration = None
                self.file_cache[key] = {
                    "id": hashlib.sha256(path.name.encode()).hexdigest()[:20],
                    "name": path.name,
                    "size": stat.st_size,
                    "duration": duration,
                    "modified": stat.st_mtime,
                }
            result.append(self.file_cache[key])
        return result

    def file_path(self, file_id: str) -> Path:
        for item in self.files():
            if item["id"] == file_id:
                return self.root / "input" / item["name"]
        raise FileNotFoundError("File audio không còn trong input.")

    def list_runs(self) -> list[dict]:
        return sorted(
            [self.state(path.parent.name) for path in self.runs.glob("*/state.json")],
            key=lambda r: r["created_at"],
            reverse=True,
        )

    def create(self, file_id: str, config: dict, name: str = "") -> dict:
        source = self.file_path(file_id)
        if any(r["status"] == "queued" for r in self.list_runs()):
            raise ValueError("Đã có một lần chạy đang chờ. Hãy đợi hoặc hủy lần chạy đó.")
        run_id = uuid.uuid4().hex
        folder = self.runs / run_id
        (folder / "source").mkdir(parents=True)
        shutil.copyfile(source, folder / "source" / source.name)
        write_json(folder / "request.json", {"source_name": source.name, "config": config})
        label = "Cohere + Gipformer · Pyannote"
        state = {
            "id": run_id,
            "name": name.strip() or label,
            "source_name": source.name,
            "source_sha256": fingerprint(folder / "source" / source.name),
            "config": config,
            "status": "queued",
            "imported": False,
            "created_at": now(),
            "finished_at": None,
        }
        write_json(folder / "state.json", state)
        if self.execute:
            self.executor.submit(self._run, run_id)
        return state

    def _run(self, run_id: str) -> None:
        directory = self.folder(run_id)
        with self.lock:
            if self.state(run_id)["status"] == "cancelled":
                return
            self.update(run_id, status="running", started_at=now())
            with (directory / "worker.log").open("w") as log:
                process = subprocess.Popen(
                    [sys.executable, "-m", "cg_pipeline.web_worker", str(self.root), run_id],
                    cwd=self.root,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            self.processes[run_id] = process
        code = process.wait()
        with self.lock:
            self.processes.pop(run_id, None)
            if self.state(run_id)["status"] == "cancelled":
                return
            if code == 0 and (directory / "result.json").exists():
                self.update(run_id, status="completed", finished_at=now())
            else:
                error = read_json(directory / "error.json", {}).get(
                    "message", "Không chạy được pipeline. Xem nhật ký của lần chạy."
                )
                self.update(run_id, status="failed", finished_at=now(), error=error)

    def cancel(self, run_id: str) -> dict:
        with self.lock:
            state = self.state(run_id)
            if state["status"] not in ("queued", "running"):
                raise ValueError("Lần chạy này đã kết thúc.")
            state = self.update(run_id, status="cancelled", finished_at=now())
            if run_id in self.processes:
                os.killpg(self.processes[run_id].pid, signal.SIGTERM)
            return state

    def source(self, run_id: str) -> Path:
        state = self.state(run_id)
        return self.folder(run_id) / "source" / Path(state["source_name"]).name

    def close(self) -> None:
        for run_id in list(self.processes):
            self.cancel(run_id)
        self.executor.shutdown(wait=False, cancel_futures=True)
