# Copyright (c) Alibaba, Inc. and its affiliates.
"""Configuration for MMMU encoder-stress probe."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class StressWeights:
    document_ocr: float = 0.30
    spatial: float = 0.20
    fine_grained: float = 0.20
    geometric: float = 0.15
    compression: float = 0.15

    def as_dict(self) -> dict[str, float]:
        return {
            'document_ocr': self.document_ocr,
            'spatial': self.spatial,
            'fine_grained': self.fine_grained,
            'geometric': self.geometric,
            'compression': self.compression,
        }


@dataclass
class ProbeConfig:
    target_size: int = 300
    text_filter_model: str = 'gpt-4o-mini'
    random_state: int = 42
    stress_weights: StressWeights = field(default_factory=StressWeights)
    blur_sigma: float = 2.0
    rotation_degrees: float = 15.0
    jpeg_quality: int = 30
    weak_encoder_drop_threshold: float = 0.30
    strong_encoder_drop_threshold: float = 0.10
    probe_types: tuple[str, ...] = (
        'baseline',
        'ocr_stress',
        'spatial_precision',
        'degraded_blur',
        'degraded_rotate',
        'degraded_jpeg',
    )

    def validate(self) -> None:
        weights = self.stress_weights.as_dict()
        total = sum(weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f'Stress weights must sum to 1.0, got {total}')
