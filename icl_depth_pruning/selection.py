"""Selection logic for ICL-rehearsal depth pruning."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("vectors must have equal, non-zero length")
    dot = sum(a * b for a, b in zip(left, right))
    na = math.sqrt(sum(a * a for a in left))
    nb = math.sqrt(sum(b * b for b in right))
    if na == 0 or nb == 0:
        raise ValueError("cosine is undefined for a zero vector")
    return dot / (na * nb)


def block_influence(layer_input: Sequence[float], layer_output: Sequence[float]) -> float:
    """Paper's default candidate criterion: 1 - cosine(h_in, h_out)."""
    return 1.0 - cosine_similarity(layer_input, layer_output)


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        raise ValueError("logits cannot be empty")
    maximum = max(logits)
    exp_values = [math.exp(value - maximum) for value in logits]
    total = sum(exp_values)
    return [value / total for value in exp_values]


def jensen_shannon_logits(full_logits: Sequence[float], pruned_logits: Sequence[float]) -> float:
    """Natural-log Jensen-Shannon divergence between next-token distributions."""
    if len(full_logits) != len(pruned_logits):
        raise ValueError("logit vectors must have equal vocabulary size")
    p, q = _softmax(full_logits), _softmax(pruned_logits)
    result = 0.0
    for a, b in zip(p, q):
        mean = (a + b) / 2.0
        if a:
            result += 0.5 * a * math.log(a / mean)
        if b:
            result += 0.5 * b * math.log(b / mean)
    return result


def mean_probe_damage(full_rows: Sequence[Sequence[float]], pruned_rows: Sequence[Sequence[float]]) -> float:
    """Average JS over answer-token distributions and probe items."""
    if len(full_rows) != len(pruned_rows) or not full_rows:
        raise ValueError("need matching, non-empty answer-token rows")
    return sum(jensen_shannon_logits(a, b) for a, b in zip(full_rows, pruned_rows)) / len(full_rows)


def select_layers(
    present_damage: Mapping[int, float],
    probe_damage: Mapping[int, float],
    budget: int,
    *,
    pool_multiplier: int = 2,
) -> list[int]:
    """Select T layers: lowest present-damage pool, then lowest ICL damage.

    Ties are resolved by ascending layer index for deterministic output.
    Scores are per-layer ICL damage on the unpruned model, as Algorithm 1.
    """
    if budget <= 0 or pool_multiplier < 1:
        raise ValueError("budget and pool_multiplier must be positive")
    if set(present_damage) != set(probe_damage):
        raise ValueError("both score maps must cover the same layers")
    if budget > len(present_damage):
        raise ValueError("budget exceeds number of layers")
    pool_size = min(len(present_damage), pool_multiplier * budget)
    candidates = sorted(present_damage, key=lambda layer: (present_damage[layer], layer))[:pool_size]
    return sorted(sorted(candidates, key=lambda layer: (probe_damage[layer], layer))[:budget])


def select_two_towers(
    tower_scores: Mapping[str, tuple[Mapping[int, float], Mapping[int, float]]],
    budget_per_tower: int,
) -> dict[str, list[int]]:
    """Paper's two-tower rule: select one tower's budget independently per tower."""
    return {
        name: select_layers(present, probe, budget_per_tower)
        for name, (present, probe) in tower_scores.items()
    }
