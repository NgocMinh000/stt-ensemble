"""Gipformer RNNT recognition for the fixed pipeline."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import sherpa_onnx
import soundfile as sf
from plans import attach_plan, load_plans, load_speech

from cg_pipeline.runtime.audio import plan_segments
from cg_pipeline.runtime.output import write_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=["gipformer"], default="gipformer")
    parser.add_argument("--windows", nargs="+", type=int, choices=[20], default=[20])
    parser.add_argument("--plans", type=Path)
    parser.add_argument(
        "--speech", type=Path, help="Speech regions (speech.json); fixed windows stay inside them"
    )
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    audio, sr = sf.read(args.audio_dir / "original.wav", dtype="float32")
    if sr != 16000:
        raise ValueError("Expected 16 kHz")
    manifest = json.loads((args.audio_dir / "manifest.json").read_text())
    plans = load_plans(args.plans, args.audio_dir)
    if not plans and args.speech is None:
        parser.error("Fixed windows need --speech")
    root = Path(os.environ["CG_MODELS_DIR"]) / "gipformer"
    runs = (
        [(name, plan["window"], "modified_beam_search") for name, plan in plans.items()]
        if plans
        else [(None, 20, "modified_beam_search")]
    )
    for plan_name, window, method in runs:
        if not plans and window not in args.windows:
            continue
        name = f"{args.model}-{window}s-{method}"
        if plan_name:
            name = plan_name
        path = args.output / f"{name}.json"
        if path.exists():
            if args.skip_existing:
                continue
            raise FileExistsError(path)
        recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(root / "encoder.onnx"),
            decoder=str(root / "decoder.onnx"),
            joiner=str(root / "joiner.onnx"),
            tokens=str(root / "tokens.txt"),
            num_threads=2,
            decoding_method=method,
            max_active_paths=4,
            modeling_unit="bpe",
            provider="cpu",
        )
        started = time.monotonic()
        segments = []
        if plan_name:
            spans = plans[plan_name]["spans"]
        else:
            # Fixed windows inside speech regions only: silence is never decoded.
            regions = [
                (start / sr, end / sr) for start, end in load_speech(args.speech, args.audio_dir)
            ]
            spans = plan_segments(audio, regions, window, padding=0)
        for i, (start, end) in enumerate(spans, 1):
            stream = recognizer.create_stream()
            clip = audio[start:end]
            padding = max(0, sr // 4 - len(clip)) if plans else 0
            stream.accept_waveform(sr, np.pad(clip, (0, padding)) if padding else clip)
            recognizer.decode_stream(stream)
            segments.append(
                {
                    "start": start / sr,
                    "end": end / sr,
                    "text": stream.result.text,
                    "status": "completed",
                    "trailing_silence_padding_seconds": padding / sr,
                }
            )
            if i % 20 == 0:
                print(f"{name} {i}/{len(spans)}", flush=True)
        result = {
            "source_sha256": manifest["source_sha256"],
            "duration": len(audio) / sr,
            "model": "g-group-ai-lab/gipformer1.5-68M-rnnt",
            "export": "dd9227dcd8705c13f33bdbe59728d546ab94480f",
            "runtime": sherpa_onnx.__version__,
            "window": window,
            "method": method,
            "reference_used_for_inference": False,
            "status": "completed",
            "seconds": time.monotonic() - started,
            "segments": segments,
        }
        if plan_name:
            attach_plan(result, plans[plan_name])
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        write_result(result, Path(name), args.output / "transcripts", overwrite=False)
        print(f"DONE {name} {result['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
