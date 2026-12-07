"""Bounded, audited recovery using the same ASR model and contiguous audio splits."""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import pairwise

import numpy as np
import torch
from transformers import StoppingCriteria

from .audio import SAMPLE_RATE

LOG = logging.getLogger(__name__)


def repeated_phrase(text: str) -> dict:
    words = [word.strip(".,!?;:").casefold() for word in text.split()]
    best = {"phrase": "", "count": 0, "words": 0}
    for width in range(1, 7):
        index = 0
        while index + width <= len(words):
            phrase = words[index : index + width]
            count = 1
            while words[index + count * width : index + (count + 1) * width] == phrase:
                count += 1
            if count >= 2 and count * width > best["words"]:
                best = {"phrase": " ".join(phrase), "count": count, "words": count * width}
            index += count * width if count >= 2 else 1
    return best


class PeriodicTokenStop(StoppingCriteria):
    """Stop a stuck attempt early; the caller must reject it unless it has EOS."""

    def __init__(self, prompt_length: int):
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        if input_ids.shape[1] - self.prompt_length < 32:
            return False
        tail = input_ids[0, -24:].tolist()
        return any(all(tail[i] == tail[i % width] for i in range(24)) for width in range(1, 7))


def quiet_split(audio: np.ndarray, start: int, end: int) -> int | None:
    if end - start < 3 * SAMPLE_RATE:
        return None
    margin = (end - start) // 3
    window = SAMPLE_RATE // 20
    candidates = range(start + margin, end - margin, window)
    point = min(candidates, key=lambda i: float(np.mean(audio[i : i + window] ** 2)))
    return point + window // 2


def hard_issues(text: str, eos: bool) -> list[str]:
    issues = []
    if not eos:
        issues.append("generation_not_finished")
    repeat = repeated_phrase(text)
    if repeat["words"] >= 12 or repeat["count"] >= 8:
        issues.append("periodic_repetition")
    return issues


def soft_issues(text: str, duration: float) -> list[str]:
    issues = []
    if duration >= 6 and len(text.split()) < 2 * duration:
        issues.append("low_text_density")
    if re.search(r"[\u0600-\u06ff\u4e00-\u9fff\uac00-\ud7af]", text):
        issues.append("unexpected_script_for_vi")
    if not text:
        issues.append("empty_asr")
    if repeated_phrase(text)["count"] >= 4:
        issues.append("suspicious_repetition")
    return issues


def check_prefix_coverage(prefix: str, whole: str) -> dict:
    """Compare independent ASR of the leading audio with the full-clip text.

    This is an omission signal, not forced alignment or a reference transcript.
    Ignore accents, punctuation and isolated matching function words.
    """

    def words(text):
        text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
        text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        return re.findall(r"\w+", text)

    first, complete = words(prefix), words(whole)
    blocks = [
        block
        for block in SequenceMatcher(None, first, complete, autojunk=False).get_matching_blocks()
        if block.size >= 2
    ]
    matched = sum(block.size for block in blocks)
    leading_missing = blocks[0].a if blocks else len(first)
    ratio = matched / len(first) if first else 0.0
    return {
        "prefix_words": len(first),
        "matched_fraction": round(ratio, 3),
        "leading_unmatched_words": leading_missing,
        "suspected_omission": len(first) >= 6
        and (ratio < 0.4 or (leading_missing >= 4 and ratio < 0.8)),
    }


@dataclass
class NodeResult:
    text: str
    parts: list[dict]
    unresolved: bool = False


class RecoveryDecoder:
    max_depth = 4

    def __init__(self, audio, processor, model, max_new_tokens):
        self.audio, self.processor, self.model = audio, processor, model
        self.max_new_tokens = max_new_tokens
        self.attempts: list[dict] = []

    def _attempt(self, start: int, end: int, depth: int) -> dict:
        clip = self.audio[start:end]
        if len(clip) < 512:
            clip = np.pad(clip, (0, 512 - len(clip)))
        inputs = self.processor(clip, sampling_rate=SAMPLE_RATE, return_tensors="pt", language="vi")
        chunk_index = inputs.pop("audio_chunk_index", None)
        if inputs["decoder_input_ids"].shape[0] != 1:
            raise RuntimeError("Recovery input must have exactly one native chunk.")
        inputs.to(self.model.device, dtype=self.model.dtype)
        prompt_length = inputs["decoder_input_ids"].shape[-1]
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                num_beams=1,
                stopping_criteria=[PeriodicTokenStop(prompt_length)],
            )
        generated = tokens[0, prompt_length:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
        finished = any(token in eos_ids for token in generated)
        decoded = self.processor.decode(
            tokens, audio_chunk_index=chunk_index, language="vi", skip_special_tokens=True
        )
        if isinstance(decoded, list):
            if len(decoded) != 1:
                raise RuntimeError("Expected one ASR transcript per recovery attempt.")
            decoded = decoded[0]
        text = " ".join(decoded.split())
        record = {
            "start": round(start / SAMPLE_RATE, 6),
            "end": round(end / SAMPLE_RATE, 6),
            "depth": depth,
            "generated_tokens": len(generated),
            "has_eos": finished,
            "text": text,
            "hard_issues": hard_issues(text, finished),
            "soft_issues": soft_issues(text, (end - start) / SAMPLE_RATE),
            "decision": "pending",
        }
        self.attempts.append(record)
        return record

    def _visit(self, start: int, end: int, depth: int, initial_record=None) -> NodeResult:
        record = initial_record if initial_record is not None else self._attempt(start, end, depth)
        record.setdefault("purpose", "segment")
        hard, soft = record["hard_issues"], record["soft_issues"]
        split = quiet_split(self.audio, start, end) if depth < self.max_depth else None
        prefix_record = None
        prefix_split = None
        # EOS and average word density do not establish that the beginning was
        # transcribed. Probe the original leading audio, without padding/silence.
        if not hard and split is not None and end - start >= 6 * SAMPLE_RATE:
            prefix_split = quiet_split(self.audio, start, min(end, start + 10 * SAMPLE_RATE))
            prefix_record = self._attempt(start, prefix_split, depth + 1)
            prefix_record["purpose"] = "prefix_check"
            prefix_record["decision"] = "coverage_check_only"
            reliable = (
                not prefix_record["hard_issues"]
                and not hard_issues(prefix_record["text"], True)
                and repeated_phrase(prefix_record["text"])["count"] < 4
                and "unexpected_script_for_vi" not in prefix_record["soft_issues"]
            )
            coverage = check_prefix_coverage(prefix_record["text"], record["text"])
            coverage["probe_reliable"] = reliable
            coverage["end"] = prefix_record["end"]
            record["prefix_coverage"] = coverage
            if reliable and coverage["suspected_omission"]:
                soft.append("missing_prefix")
                split = prefix_split
        if (hard or soft) and split is not None:
            first = self._visit(
                start,
                split,
                depth + 1,
                initial_record=prefix_record if split == prefix_split else None,
            )
            second = self._visit(split, end, depth + 1)
            children = NodeResult(
                " ".join(filter(None, [first.text, second.text])),
                first.parts + second.parts,
                first.unresolved or second.unresolved,
            )
            # A sparse but valid parent is retained if smaller clips introduce
            # more repetition or cannot yield usable text. Both trials stay in audit.
            child_repeat = repeated_phrase(children.text)
            parent_repeat = repeated_phrase(record["text"])
            child_clean = child_repeat["count"] < 4 and not hard_issues(children.text, True)
            retains_content = len(children.text.split()) >= len(record["text"].split()) or (
                "suspicious_repetition" in soft
                and len(children.text.split()) - child_repeat["words"]
                >= len(record["text"].split()) - parent_repeat["words"]
            )
            use_children = bool(hard) or (
                not children.unresolved and child_clean and retains_content
            )
            if use_children:
                record["decision"] = (
                    "split_to_restore_prefix"
                    if "missing_prefix" in soft
                    else "split_at_quiet_point"
                )
                record["split_sample"] = split
                return children
            record["decision"] = "retained_parent_after_comparison"
        else:
            record["decision"] = "unresolved" if hard else "accepted"
        part = {
            "start": round(start / SAMPLE_RATE, 6),
            "end": round(end / SAMPLE_RATE, 6),
            "text": "" if hard else record["text"],
            "quality_flags": hard + soft,
            "status": "unresolved" if hard else "decoded",
        }
        return NodeResult(part["text"], [part], bool(hard))

    def decode(self, start: int, end: int) -> dict:
        self.attempts = []
        # Preserve the processor's native long-form boundaries. No fixed 15 s cap.
        maximum = self.processor.feature_extractor.max_audio_clip_s
        if end - start > maximum * SAMPLE_RATE:
            chunks = self.processor.feature_extractor._split_audio_chunks_energy(
                torch.from_numpy(self.audio[start:end])
            )
            lengths = [len(chunk) for chunk in chunks]
        else:
            lengths = [end - start]
        if sum(lengths) != end - start:
            raise RuntimeError("Native ASR chunks do not cover the complete input turn.")
        parts, offset = [], start
        for length in lengths:
            result = self._visit(offset, offset + length, 0)
            parts.extend(result.parts)
            offset += length
        if (
            not parts
            or parts[0]["start"] != round(start / SAMPLE_RATE, 6)
            or parts[-1]["end"] != round(end / SAMPLE_RATE, 6)
        ):
            raise RuntimeError("Recovery lost input audio coverage.")
        if any(a["end"] != b["start"] for a, b in pairwise(parts)):
            raise RuntimeError("Recovery audio parts overlap or have gaps.")
        unresolved = any(part["status"] == "unresolved" for part in parts)
        used_ranges = {
            (part["start"], part["end"]) for part in parts if part["status"] == "decoded"
        }
        for attempt in self.attempts:
            attempt["used_in_output"] = (
                attempt["start"],
                attempt["end"],
            ) in used_ranges and not attempt["hard_issues"]
        flags = sorted({flag for part in parts for flag in part["quality_flags"]})
        return {
            "start": round(start / SAMPLE_RATE, 3),
            "end": round(end / SAMPLE_RATE, 3),
            "text": " ".join(
                part["text"] if part["status"] == "decoded" else "[CẦN KIỂM TRA AUDIO]"
                for part in parts
            ).strip(),
            "status": "needs_review" if unresolved or flags else "decoded",
            "quality_flags": flags,
            "asr_parts": parts,
            "asr_attempts": list(self.attempts),
            "native_audio_chunks": len(lengths),
        }
