import argparse
import json
import shutil
import sys
from importlib.metadata import version

from . import __version__
from .models import download_models, validate_models
from .pipeline import transcribe
from .runtime.cli import configure_privacy


def main(argv=None):
    configure_privacy()
    parser = argparse.ArgumentParser(
        description="Cohere + Gipformer + Pyannote: audio -> timestamped text"
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("download", "doctor", "transcribe"):
        item = sub.add_parser(command)
        item.add_argument("--models-dir", default="models")
        if command == "transcribe":
            item.add_argument("audio")
            item.add_argument("--output-dir", required=True)
            item.add_argument("--progress-file")
            item.add_argument("--json", action="store_true", help="Write result JSON to stdout")
    args = parser.parse_args(argv)
    try:
        if args.command == "download":
            download_models(args.models_dir)
            print("Model download completed.")
        elif args.command == "doctor":
            import sherpa_onnx
            import torch
            from pyannote.audio import Pipeline  # noqa: F401
            from torchcodec.decoders import AudioDecoder  # noqa: F401
            from transformers import CohereAsrForConditionalGeneration  # noqa: F401

            report = {
                name: version(name)
                for name in (
                    "torch",
                    "torchaudio",
                    "torchcodec",
                    "transformers",
                    "pyannote.audio",
                    "sherpa-onnx",
                    "rapidfuzz",
                )
            }
            report.update(
                {
                    "ffmpeg": shutil.which("ffmpeg"),
                    "cuda_available": torch.cuda.is_available(),
                    "torch_cuda": torch.version.cuda,
                    "sherpa_runtime": sherpa_onnx.__version__,
                }
            )
            if torch.cuda.is_available():
                report["gpu"] = torch.cuda.get_device_name(0)
            print(json.dumps(report, indent=2))
            if not report["ffmpeg"] or not report["cuda_available"]:
                raise RuntimeError("FFmpeg and CUDA are required")
            validate_models(args.models_dir)
            print("All required local model files found.")
        else:
            result = transcribe(
                args.audio,
                args.output_dir,
                models_dir=args.models_dir,
                progress_file=args.progress_file,
            )
            print(
                json.dumps(result, ensure_ascii=False)
                if args.json
                else f"Completed: {args.output_dir}/transcript.json"
            )
        return 0
    except Exception as error:  # noqa: BLE001 -- CLI boundary reports actionable errors.
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
