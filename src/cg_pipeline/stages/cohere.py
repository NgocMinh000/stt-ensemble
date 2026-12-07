"""Cohere recognition branches used by the fixed pipeline."""

from __future__ import annotations

import argparse
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import soundfile as sf
from plans import attach_plan, load_plans

from cg_pipeline.runtime.audio import SAMPLE_RATE, plan_segments
from cg_pipeline.runtime.models import local_models
from cg_pipeline.runtime.output import write_result
from cg_pipeline.runtime.precision import cohere_dtype

CASES = {"original8": {}, "dynamic-beam4": {"audio": "dynamic", "beams": 4}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("cases", nargs="*")
    parser.add_argument("--plans", type=Path)
    args = parser.parse_args()
    plans = load_plans(args.plans, args.audio_dir)
    if plans:
        if args.cases:
            parser.error("Select cases or --plans, not both")
        args.cases = list(plans)
        CASES.update({name: {"window": plan["window"]} for name, plan in plans.items()})
    if not args.cases or any(case not in CASES for case in args.cases):
        parser.error("Select known cases or a plans file")
    if any((args.output / f"{case}.json").exists() for case in args.cases):
        parser.error("Experiment result already exists")
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    import torch
    from transformers import AutoProcessor, CohereAsrForConditionalGeneration

    from cg_pipeline.runtime.recovery import (
        PeriodicTokenStop,
        RecoveryDecoder,
        hard_issues,
        soft_issues,
    )

    class CohereDecoder(RecoveryDecoder):
        def __init__(self, *a, config, **kw):
            super().__init__(*a, **kw)
            self.config = config

        def _attempt(self, start, end, depth):
            config = self.config
            clip = self.audio[start:end].copy()
            clip = np.pad(clip, (0, max(0, 512 - len(clip))))
            inputs = self.processor(
                clip, sampling_rate=SAMPLE_RATE, return_tensors="pt", language="vi"
            )
            chunk = inputs.pop("audio_chunk_index", None)
            if inputs["decoder_input_ids"].shape[0] != 1:
                raise ValueError("Experiment requires one native chunk")
            inputs.to(self.model.device, dtype=self.model.dtype)
            prompt = inputs["decoder_input_ids"].shape[-1]
            beams = config.get("beams", 1)
            options = {"num_beams": beams, "do_sample": False, "max_new_tokens": 512}
            if beams == 1:
                options["stopping_criteria"] = [PeriodicTokenStop(prompt)]
            else:
                options["length_penalty"] = 1.0
            with torch.inference_mode():
                out = self.model.generate(**inputs, **options)
            tokens = out[0, prompt:].tolist()
            eos = self.model.generation_config.eos_token_id
            finished = any(token in ([eos] if isinstance(eos, int) else eos) for token in tokens)
            text = self.processor.decode(
                out, audio_chunk_index=chunk, language="vi", skip_special_tokens=True
            )
            text = " ".join((text[0] if isinstance(text, list) else text).split())
            record = {
                "start": start / SAMPLE_RATE,
                "end": end / SAMPLE_RATE,
                "depth": depth,
                "generated_tokens": len(tokens),
                "has_eos": finished,
                "text": text,
                "hard_issues": hard_issues(text, finished),
                "soft_issues": soft_issues(text, (end - start) / SAMPLE_RATE),
                "decision": "pending",
            }
            self.attempts.append(record)
            return record

    original, sr = sf.read(args.audio_dir / "original.wav", dtype="float32")
    if sr != SAMPLE_RATE:
        raise ValueError("Expected 16 kHz")
    cohere, _, manifest = local_models(Path(os.environ["CG_MODELS_DIR"]))
    processor = AutoProcessor.from_pretrained(cohere, local_files_only=True)
    dtype = cohere_dtype(torch)
    print(f"Cohere precision: {dtype}", flush=True)
    model = (
        CohereAsrForConditionalGeneration.from_pretrained(
            cohere, local_files_only=True, dtype=dtype
        )
        .to("cuda")
        .eval()
    )
    audio_manifest = json.loads((args.audio_dir / "manifest.json").read_text())
    for case in args.cases:
        config = CASES[case]
        torch.manual_seed(0)
        audio, rate = sf.read(
            args.audio_dir / f"{config.get('audio', 'original')}.wav", dtype="float32"
        )
        if rate != sr or len(audio) != len(original):
            raise ValueError("Enhanced audio timeline does not match original")
        spans = plan_segments(
            original, [(0, len(original) / sr)], config.get("window", 8), padding=0
        )
        if case in plans:
            spans = plans[case]["spans"]
        decoder = CohereDecoder(audio, processor, model, 512, config=config)
        segments = []
        started = time.monotonic()
        print(f"START {case} {len(spans)} spans", flush=True)
        for index, (start, end) in enumerate(spans, 1):
            subspans = [(start, end)]
            nodes = [decoder._visit(left, right, 0) for left, right in subspans]
            segments.append(
                {
                    "start": start / sr,
                    "end": end / sr,
                    "text": " ".join(node.text for node in nodes),
                    "status": "needs_review"
                    if any(node.unresolved for node in nodes)
                    else "completed",
                    "parts": [part for node in nodes for part in node.parts],
                    "asr_subspans": subspans,
                }
            )
            if index % 15 == 0:
                print(f"{case} {index}/{len(spans)}", flush=True)
        result = {
            "source": audio_manifest["source"],
            "source_sha256": audio_manifest["source_sha256"],
            "duration": len(original) / sr,
            "case": case,
            "config": config,
            "models": manifest,
            "dtype": str(dtype),
            "versions": {
                name: version(name) for name in ("torch", "transformers", "pyannote.audio")
            },
            "audio_variant": audio_manifest["variants"][config.get("audio", "original")],
            "seconds": time.monotonic() - started,
            "segments": segments,
            "attempts": decoder.attempts,
            "status": "incomplete"
            if any(s["status"] == "needs_review" for s in segments)
            else "completed",
            "boundary_basis": "quiet points on original waveform",
            "reference_used_for_inference": False,
        }
        path = args.output / f"{case}.json"
        if case in plans:
            attach_plan(result, plans[case])
            result["boundary_basis"] = plans[case]["basis"]
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_result(result, Path(case), args.output / "transcripts", overwrite=False)
        print(f"DONE {case} {result['seconds']:.1f}s {result['status']}", flush=True)
        del decoder


if __name__ == "__main__":
    main()
