"""Download once, record immutable revisions, infer from local files only."""

from __future__ import annotations

import json
from pathlib import Path

SPECS = {
    "cohere": ("CohereLabs/cohere-transcribe-03-2026", "config.json"),
    "pyannote": ("pyannote/speaker-diarization-community-1", "segmentation/pytorch_model.bin"),
}
REVISIONS = {
    "cohere": "d552dadc2922ba6f6c1f994f8db904d52dcaf942",
    "pyannote": "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee",
}


def read_manifest(root: Path) -> dict:
    path = root / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


def local_models(root: Path) -> tuple[Path, Path, dict]:
    manifest = read_manifest(root)
    for key, (repo, probe) in SPECS.items():
        if key not in manifest or not (root / manifest[key]["path"] / probe).is_file():
            raise RuntimeError(f"Chưa có model {repo}. Chạy: cg-stt download --models-dir {root}")
    return root / manifest["cohere"]["path"], root / manifest["pyannote"]["path"], manifest
