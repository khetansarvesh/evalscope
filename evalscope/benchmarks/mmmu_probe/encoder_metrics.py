# Copyright (c) Alibaba, Inc. and its affiliates.
"""Encoder-health metrics from probe outputs (within-model degradation delta)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EncoderHealthReport:
    baseline_acc: float
    degraded_acc: float
    degradation_delta: float
    ocr_acc: float | None
    spatial_acc: float | None
    encoder_health_score: float
    verdict: str
    by_axis: dict[str, float]
    by_probe_type: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            'baseline_acc': self.baseline_acc,
            'degraded_acc': self.degraded_acc,
            'degradation_delta': self.degradation_delta,
            'ocr_acc': self.ocr_acc,
            'spatial_acc': self.spatial_acc,
            'encoder_health_score': self.encoder_health_score,
            'verdict': self.verdict,
            'by_axis': self.by_axis,
            'by_probe_type': self.by_probe_type,
        }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def compute_encoder_health(
    rows: list[dict[str, Any]],
    *,
    weak_threshold: float = 0.30,
    strong_threshold: float = 0.10,
) -> EncoderHealthReport:
    """
    Compute encoder-health from rows containing at least:
    {probe_type, acc (0/1), stress_axis}
    """
    by_probe: dict[str, list[float]] = defaultdict(list)
    by_axis: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        acc = row.get('acc')
        if acc is None:
            continue
        by_probe[str(row.get('probe_type', 'unknown'))].append(float(acc))
        by_axis[str(row.get('stress_axis', 'unknown'))].append(float(acc))

    probe_means = {k: _mean(v) for k, v in by_probe.items()}
    axis_means = {k: _mean(v) for k, v in by_axis.items()}

    baseline = probe_means.get('baseline', 0.0)
    degraded_types = [t for t in probe_means if t.startswith('degraded_')]
    degraded_acc = _mean([probe_means[t] for t in degraded_types]) if degraded_types else baseline
    delta = baseline - degraded_acc

    ocr_acc = probe_means.get('ocr_stress')
    spatial_acc = probe_means.get('spatial_precision')

    # Higher score = healthier encoder (small degradation + good OCR/spatial).
    ocr_component = ocr_acc if ocr_acc is not None else baseline
    spatial_component = spatial_acc if spatial_acc is not None else baseline
    health = max(0.0, min(1.0, (1.0 - delta) * 0.5 + ocr_component * 0.25 + spatial_component * 0.25))

    if delta >= weak_threshold:
        verdict = 'weak_encoder'
    elif delta <= strong_threshold:
        verdict = 'strong_encoder'
    else:
        verdict = 'moderate_encoder'

    return EncoderHealthReport(
        baseline_acc=baseline,
        degraded_acc=degraded_acc,
        degradation_delta=delta,
        ocr_acc=ocr_acc,
        spatial_acc=spatial_acc,
        encoder_health_score=health,
        verdict=verdict,
        by_axis=axis_means,
        by_probe_type=probe_means,
    )
