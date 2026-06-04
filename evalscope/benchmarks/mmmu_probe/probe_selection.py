# Copyright (c) Alibaba, Inc. and its affiliates.
"""Stress-stratified probe selection (~300 samples)."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from evalscope.utils.logger import get_logger

from .config import ProbeConfig, StressWeights
from .stress_classifier import STRESS_AXES, classify_stress_axis

logger = get_logger()


def _allocate_counts(target_size: int, weights: StressWeights) -> dict[str, int]:
    raw = weights.as_dict()
    counts = {axis: int(round(target_size * w)) for axis, w in raw.items()}
    diff = target_size - sum(counts.values())
    if diff != 0:
        primary = max(raw, key=raw.get)
        counts[primary] += diff
    return counts


def select_probe_samples(
    samples: list[dict[str, Any]],
    config: ProbeConfig,
) -> list[dict[str, Any]]:
    """Select stratified probe set across encoder-stress axes."""
    config.validate()
    target = min(config.target_size, len(samples))
    if target == 0:
        return []

    rng = random.Random(config.random_state)
    by_axis: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        axis = sample.get('stress_axis') or classify_stress_axis(sample)
        sample = {**sample, 'stress_axis': axis}
        by_axis[axis].append(sample)

    allocations = _allocate_counts(target, config.stress_weights)
    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()

    for axis in STRESS_AXES:
        pool = by_axis.get(axis, [])
        rng.shuffle(pool)
        need = allocations.get(axis, 0)
        picked = 0
        for sample in pool:
            if picked >= need:
                break
            gid = int(sample['global_index'])
            if gid in used_indices:
                continue
            selected.append(sample)
            used_indices.add(gid)
            picked += 1

    if len(selected) < target:
        remaining = [s for s in samples if int(s['global_index']) not in used_indices]
        rng.shuffle(remaining)
        for sample in remaining:
            if len(selected) >= target:
                break
            gid = int(sample['global_index'])
            if gid in used_indices:
                continue
            axis = sample.get('stress_axis') or classify_stress_axis(sample)
            selected.append({**sample, 'stress_axis': axis})
            used_indices.add(gid)

    logger.info(
        f'Selected {len(selected)} probe samples (target={target}). '
        f'Axis distribution: {_axis_distribution(selected)}'
    )
    return selected


def _axis_distribution(samples: list[dict[str, Any]]) -> dict[str, int]:
    dist: dict[str, int] = defaultdict(int)
    for sample in samples:
        dist[str(sample.get('stress_axis', 'unknown'))] += 1
    return dict(dist)
