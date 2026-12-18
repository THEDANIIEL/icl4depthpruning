"""Minimal inference backend protocol and model-agnostic scoring adapter.

This module deliberately has no transformers dependency. A model adapter supplies
per-token logits for the intact and single-layer-ablated model on identical
prompts and answer prefixes.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeAlias

from .selection import mean_probe_damage

LogitRows: TypeAlias = Sequence[Sequence[float]]
ForwardFn: TypeAlias = Callable[[Sequence[int], int | None], LogitRows]


def score_layer_probe(
    forward: ForwardFn,
    prompts: Sequence[Sequence[int]],
    answer_lengths: Sequence[int],
    layer: int,
) -> float:
    """Average JS on answer-token positions with no demo-vs-demo leakage.

    `forward(tokens, ablate_layer)` must return next-token logits for every
    position. For each probe, rows are sliced to the answer span; same tokenized
    prompt and gold answer prefix are used for intact and ablated passes.
    `answer_lengths` denotes number of next-token predictions in the answer.
    """
    if len(prompts) != len(answer_lengths) or not prompts:
        raise ValueError("prompts and answer_lengths must be matching and non-empty")
    full_rows: list[Sequence[float]] = []
    pruned_rows: list[Sequence[float]] = []
    for tokens, answer_len in zip(prompts, answer_lengths):
        if answer_len <= 0 or answer_len >= len(tokens):
            raise ValueError("answer length must be positive and shorter than token sequence")
        intact = forward(tokens, None)
        ablated = forward(tokens, layer)
        if len(intact) != len(tokens) or len(ablated) != len(tokens):
            raise ValueError("forward must return one next-token logit row per input token")
        start = len(tokens) - answer_len
        # Causal logits at position i predict token i+1. The preceding position
        # predicts the first answer token, so include positions [start-1, end-1).
        full_rows.extend(intact[start - 1 : len(tokens) - 1])
        pruned_rows.extend(ablated[start - 1 : len(tokens) - 1])
    return mean_probe_damage(full_rows, pruned_rows)
