"""Four-candidate / five-pass no-Qwen preset, with isolated model processes."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .io_utils import write_json
from .models import validate_models
from .runtime.cli import configure_privacy


class PipelineError(RuntimeError):
    """Inference failed; output directory retains stage logs and partial artifacts."""


def transcribe(audio, output_dir, *, models_dir="models", progress_file=None):
    """Return the final result dict and write transcript.json/txt/srt.

    CUDA is required for Cohere and Pyannote; Gipformer runs on CPU.
    output_dir must be new. Call serially per GPU or provide an external GPU queue.
    """
    configure_privacy()
    source, output, models = (
        Path(audio).resolve(),
        Path(output_dir).resolve(),
        Path(models_dir).resolve(),
    )
    progress = Path(progress_file).resolve() if progress_file else None
    if not source.is_file():
        raise FileNotFoundError(source)
    validate_models(models)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    import torch

    if not torch.cuda.is_available():
        raise PipelineError("CUDA unavailable; this preset requires an NVIDIA GPU")
    from .runtime.audio import decode_audio
    from .runtime.output import write_result

    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    audio_dir = output / "audio"
    audio_dir.mkdir()

    def notify(message):
        if progress:
            write_json(progress, {"stage": "processing", "message": message})

    try:
        notify("Chuẩn hóa audio và cân âm lượng")
        waveform = decode_audio(source, audio_dir / "original.wav")
        filters = "dynaudnorm=f=250:g=15:p=0.9:m=5"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-i",
                str(audio_dir / "original.wav"),
                "-af",
                filters,
                "-ar",
                "16000",
                "-c:a",
                "pcm_f32le",
                str(audio_dir / "dynamic.wav"),
            ],
            check=True,
        )
        variants = {
            name: {
                "samples": len(waveform),
                "rate": 16000,
                "sha256": hashlib.sha256((audio_dir / f"{name}.wav").read_bytes()).hexdigest(),
            }
            for name in ("original", "dynamic")
        }
        variants["dynamic"]["filters"] = filters
        write_json(
            audio_dir / "manifest.json",
            {
                "source": str(source),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "variants": variants,
            },
        )
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.update(
            {
                "CG_MODELS_DIR": str(models),
                "OMP_NUM_THREADS": "4",
                "HF_HUB_OFFLINE": "1",
                "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            }
        )
        stages = Path(__file__).parent / "stages"

        def run(script, *parameters, log, message):
            notify(message)
            path = output / log
            with path.open("w", encoding="utf-8") as stream:
                process = subprocess.run(
                    [sys.executable, str(stages / script), *map(str, parameters)],
                    cwd=output,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if process.returncode:
                raise PipelineError(
                    f"{message} failed; see {path}\n{path.read_text(errors='replace')[-1500:]}"
                )

        run(
            "planning.py",
            audio_dir,
            output,
            log="pyannote.log",
            message="Pyannote · mốc đổi 3 người nói",
        )
        document = json.loads((output / "plans.json").read_text())
        document["plans"] = {"continuous-speaker-12s": document["plans"]["continuous-speaker-12s"]}
        plan = output / "selected-plans.json"
        write_json(plan, document)
        run(
            "cohere.py",
            audio_dir,
            output / "cohere",
            "dynamic-beam4",
            "original8",
            log="cohere-base.log",
            message="Cohere · beam search và audio gốc",
        )
        fallback = output / "cohere-fallback.json"
        run(
            "consensus.py",
            fallback,
            output / "cohere/dynamic-beam4.json",
            output / "cohere/original8.json",
            "--method",
            "medoid",
            log="cohere-fallback.log",
            message="Cohere · phục hồi đoạn lỗi",
        )
        run(
            "cohere.py",
            audio_dir,
            output / "cohere",
            "--plans",
            plan,
            log="cohere-pyannote.log",
            message="Cohere · biên Pyannote 12 giây",
        )
        run(
            "gipformer.py",
            audio_dir,
            output / "gipformer",
            "--model",
            "gipformer",
            "--windows",
            20,
            log="gipformer-base.log",
            message="Gipformer · đoạn 20 giây",
        )
        run(
            "gipformer.py",
            audio_dir,
            output / "gipformer",
            "--model",
            "gipformer",
            "--plans",
            plan,
            log="gipformer-pyannote.log",
            message="Gipformer · biên Pyannote 12 giây",
        )
        anchor = output / "cohere/original8.json"
        run(
            "fusion.py",
            output / "combined.json",
            fallback,
            output / "gipformer/gipformer-20s-modified_beam_search.json",
            output / "cohere/continuous-speaker-12s.json",
            output / "gipformer/continuous-speaker-12s.json",
            "--anchor",
            anchor,
            log="consensus.log",
            message="Gộp 4 transcript và căn timestamp",
        )
        result = json.loads((output / "combined.json").read_text())
        result.update(
            {
                "source": str(source),
                "preset": "pyannote-no-qwen",
                "package_version": "1.0.0",
                "processing": {"timings_seconds": {"total": time.monotonic() - started}},
            }
        )
        write_result(result, Path("transcript"), output, overwrite=False)
        if progress:
            write_json(
                progress,
                {
                    "stage": "completed",
                    "segments": len(result["segments"]),
                    "result": str(output / "transcript.json"),
                },
            )
        return result
    except Exception as error:
        write_json(output / "error.json", {"type": type(error).__name__, "message": str(error)})
        if progress:
            write_json(progress, {"stage": "failed", "message": str(error)})
        raise
