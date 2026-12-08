"""Three-candidate / three-pass no-Qwen preset, with isolated model processes."""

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
    background = []

    def notify(message):
        if progress:
            write_json(progress, {"stage": "processing", "message": message})

    try:
        notify("Chuẩn hóa audio")
        waveform = decode_audio(source, audio_dir / "original.wav")
        variants = {
            "original": {
                "samples": len(waveform),
                "rate": 16000,
                "sha256": hashlib.sha256((audio_dir / "original.wav").read_bytes()).hexdigest(),
            }
        }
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

        def start(script, *parameters, log):
            path = output / log
            with path.open("w", encoding="utf-8") as stream:
                process = subprocess.Popen(
                    [sys.executable, str(stages / script), *map(str, parameters)],
                    cwd=output,
                    env=environment,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            return process, path

        def finish(process, path, message):
            if process.wait():
                raise PipelineError(
                    f"{message} failed; see {path}\n{path.read_text(errors='replace')[-1500:]}"
                )

        def run(script, *parameters, log, message):
            notify(message)
            finish(*start(script, *parameters, log=log), message)

        run(
            "planning.py",
            audio_dir,
            output,
            log="pyannote.log",
            message="Pyannote · vùng có tiếng nói và mốc đổi người nói",
        )
        document = json.loads((output / "plans.json").read_text())
        document["plans"] = {"continuous-speaker-8s": document["plans"]["continuous-speaker-8s"]}
        plan = output / "selected-plans.json"
        write_json(plan, document)
        # Gipformer runs on CPU, in the background while Cohere uses the GPU. Both of its
        # passes stay inside the speech regions Pyannote found, as do the plan spans.
        gipformer_base = start(
            "gipformer.py",
            audio_dir,
            output / "gipformer",
            "--model",
            "gipformer",
            "--windows",
            20,
            "--speech",
            output / "speech.json",
            log="gipformer-base.log",
        )
        background.append(gipformer_base[0])
        gipformer_plan = start(
            "gipformer.py",
            audio_dir,
            output / "gipformer",
            "--model",
            "gipformer",
            "--plans",
            plan,
            log="gipformer-pyannote.log",
        )
        background.append(gipformer_plan[0])
        run(
            "cohere.py",
            audio_dir,
            output / "cohere",
            "--plans",
            plan,
            log="cohere.log",
            message="Cohere · biên Pyannote 8 giây",
        )
        notify("Gipformer · đoạn 20 giây và biên Pyannote 8 giây")
        finish(*gipformer_base, "Gipformer · đoạn 20 giây")
        finish(*gipformer_plan, "Gipformer · biên Pyannote 8 giây")
        # Timestamps follow the Gipformer segments on Pyannote boundaries (<= 8 s):
        # the vote agrees with Gipformer far more often than with Cohere. The same
        # Gipformer segments replace Cohere segments that recovery could not decode.
        gipformer_speaker = output / "gipformer/continuous-speaker-8s.json"
        run(
            "fusion.py",
            output / "combined.json",
            output / "gipformer/gipformer-20s-modified_beam_search.json",
            output / "cohere/continuous-speaker-8s.json",
            gipformer_speaker,
            "--anchor",
            gipformer_speaker,
            "--fill-unresolved",
            gipformer_speaker,
            log="consensus.log",
            message="Gộp 3 transcript và căn timestamp",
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
    finally:
        for process in background:
            if process.poll() is None:
                process.kill()
                process.wait()
