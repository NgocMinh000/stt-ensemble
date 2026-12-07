"""Download immutable checkpoints; credentials remain with huggingface_hub."""

from pathlib import Path

from .io_utils import write_json
from .runtime.models import REVISIONS, local_models

GIPFORMER = "dd9227dcd8705c13f33bdbe59728d546ab94480f"
GIP_FILES = ["encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt", "config.json"]


def validate_models(models_dir):
    root = Path(models_dir).resolve()
    cohere, pyannote, manifest = local_models(root)
    for name, revision in REVISIONS.items():
        if manifest[name]["revision"] != revision:
            raise ValueError(f"Unexpected {name} revision; run cg-stt download")
    required = [
        cohere / "model.safetensors",
        pyannote / "config.yaml",
        pyannote / "embedding/pytorch_model.bin",
        pyannote / "plda/plda.npz",
        pyannote / "plda/xvec_transform.npz",
    ]
    required += [root / "gipformer" / name for name in GIP_FILES]
    missing = [str(path) for path in required if not path.is_file()]
    if not (pyannote / "plda").is_dir() or not list((pyannote / "plda").glob("*")):
        missing.append(str(pyannote / "plda"))
    if missing:
        raise RuntimeError("Missing model assets; run cg-stt download: " + ", ".join(missing))
    gip_manifest = root / "gipformer-revision.json"
    if gip_manifest.is_file():
        import json

        if json.loads(gip_manifest.read_text())["revision"] != GIPFORMER:
            raise ValueError("Unexpected Gipformer revision")
    else:
        raise RuntimeError("Missing Gipformer revision metadata; run cg-stt download")
    return manifest


def download_models(models_dir):
    from huggingface_hub import hf_hub_download, snapshot_download

    root = Path(models_dir).resolve()
    specifications = {
        "cohere": ("CohereLabs/cohere-transcribe-03-2026", REVISIONS["cohere"], "config.json"),
        "pyannote": (
            "pyannote/speaker-diarization-community-1",
            REVISIONS["pyannote"],
            "config.yaml",
        ),
        "gipformer": ("g-group-ai-lab/gipformer1.5-68M-rnnt", GIPFORMER, "config.json"),
    }
    for repo, revision, probe in specifications.values():
        hf_hub_download(repo, probe, revision=revision, dry_run=True)
    manifest = {}
    for name, (repo, revision, _) in specifications.items():
        relative = Path("gipformer") if name == "gipformer" else Path(name) / revision
        options = {}
        if name == "cohere":
            options["ignore_patterns"] = ["demo/*", "*.bin", "*.py", ".gitattributes"]
        elif name == "pyannote":
            options["allow_patterns"] = [
                "config.yaml",
                "segmentation/*",
                "embedding/*",
                "plda/*",
                "README.md",
                "LICENSE*",
            ]
        else:
            options["allow_patterns"] = GIP_FILES + ["README.md", "LICENSE*"]
        snapshot_download(repo, revision=revision, local_dir=root / relative, **options)
        record = {"repo_id": repo, "revision": revision, "path": str(relative)}
        if name == "gipformer":
            write_json(root / "gipformer-revision.json", record)
        else:
            manifest[name] = record
    write_json(root / "manifest.json", manifest)
    validate_models(root)
    return manifest
