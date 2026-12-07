"""Reference-free word voting across independent ASR transcripts of the same audio."""

from __future__ import annotations

from collections import Counter

from rapidfuzz.distance import Levenshtein
from text import normalize


def consensus(texts, *, align_gaps=False, longest_anchor=False):
    """Vote at anchor word positions and insertion gaps. Ties keep the anchor."""
    sequences = [normalize(text).split() for text in texts]
    if longest_anchor:
        longest = max(range(len(sequences)), key=lambda i: len(sequences[i]))
        sequences.insert(0, sequences.pop(longest))
    anchor = sequences[0]
    words = [[word] for word in anchor]
    gaps = [[()] for _ in range(len(anchor) + 1)]
    for sequence in sequences[1:]:
        mapped = [None] * len(anchor)
        inserted = [[] for _ in range(len(anchor) + 1)]
        for op in Levenshtein.opcodes(anchor, sequence):
            if op.tag in {"equal", "replace"}:
                a = anchor[op.src_start : op.src_end]
                b = sequence[op.dest_start : op.dest_end]
                for i in range(min(len(a), len(b))):
                    mapped[op.src_start + i] = b[i]
                if len(b) > len(a):
                    inserted[op.src_end].extend(b[len(a) :])
            elif op.tag == "insert":
                inserted[op.src_start].extend(sequence[op.dest_start : op.dest_end])
        for i, value in enumerate(mapped):
            words[i].append(value)
        for i, value in enumerate(inserted):
            gaps[i].append(tuple(value))
    voted = []
    for i in range(len(anchor) + 1):
        if align_gaps and any(gaps[i]):
            # Different hypotheses can agree on words inside a longer insertion
            # without agreeing on the entire phrase. Align those words as well.
            voted.extend(
                consensus(
                    [" ".join(gap) for gap in gaps[i]],
                    align_gaps=True,
                    longest_anchor=True,
                ).split()
            )
        else:
            voted.extend(Counter(gaps[i]).most_common(1)[0][0])
        if i < len(anchor):
            word = Counter(words[i]).most_common(1)[0][0]
            if word is not None:
                voted.append(word)
    return " ".join(voted)
