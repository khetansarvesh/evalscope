# Copyright (c) Alibaba, Inc. and its affiliates.
"""End-to-end MMMU encoder probe pipeline orchestrator."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evalscope.utils.logger import get_logger

from .config import ProbeConfig
from .data_loader import load_mmmu_eval_dataset
from .encoder_metrics import compute_encoder_health
from .probe_generator import generate_probe_variants
from .probe_selection import select_probe_samples
from .stress_classifier import classify_stress_axis
from .text_filter import TextOnlyFilter

logger = get_logger()


class MMMUProbePipeline:
    def __init__(self, config: ProbeConfig | None = None):
        self.config = config or ProbeConfig()
        self.config.validate()

    def run(
        self,
        data_dir: str | Path,
        *,
        output_path: str | Path | None = None,
        cache_path: str | Path | None = None,
    ) -> dict[str, Any]:
        samples = [s.to_dict() for s in load_mmmu_eval_dataset(data_dir)]

        text_filter = TextOnlyFilter(
            model=self.config.text_filter_model,
            cache_path=cache_path,
        )
        vision_critical, dropped = text_filter.filter_samples(samples)

        for sample in vision_critical:
            sample['stress_axis'] = classify_stress_axis(sample)

        selected = select_probe_samples(vision_critical, self.config)
        selected_indices = [int(s['global_index']) for s in selected]

        manifest: list[dict[str, Any]] = []
        for sample in selected:
            manifest.extend(generate_probe_variants(sample, self.config))

        # Demo encoder metric on shipped baseline acc (single model reference).
        metric_rows = []
        for sample in selected:
            if sample.get('acc') is None:
                continue
            metric_rows.append(
                {
                    'global_index': sample['global_index'],
                    'stress_axis': sample.get('stress_axis'),
                    'probe_type': 'baseline',
                    'acc': sample['acc'],
                }
            )
        health = compute_encoder_health(
            metric_rows,
            weak_threshold=self.config.weak_encoder_drop_threshold,
            strong_threshold=self.config.strong_encoder_drop_threshold,
        )

        result = {
            'benchmark': 'mmmu',
            'strategy': 'multimodal_encoder_probe',
            'method': 'text-filter + encoder-stress stratification + probe variants',
            'original_size': len(samples),
            'vision_critical_size': len(vision_critical),
            'text_filtered_out': len(dropped),
            'pruned_size': len(selected),
            'reduction_pct': round(100.0 * (1 - len(selected) / max(len(samples), 1)), 1),
            'target_size': self.config.target_size,
            'selected_indices': selected_indices,
            'stress_distribution': _count_axis(selected),
            'subject_distribution': _count_subject(selected),
            'probe_manifest_size': len(manifest),
            'encoder_health_demo': health.to_dict(),
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'samples': [
                {
                    'global_index': s['global_index'],
                    'subject': s['subject'],
                    'local_index': s['local_index'],
                    'stress_axis': s.get('stress_axis'),
                    'topic_difficulty': s.get('topic_difficulty'),
                    'img_type': s.get('img_type'),
                    'acc': s.get('acc'),
                }
                for s in selected
            ],
        }

        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2))
            logger.info(f'Wrote probe indices to {out}')

        return result


def _count_axis(samples: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in samples:
        axis = str(s.get('stress_axis', 'unknown'))
        out[axis] = out.get(axis, 0) + 1
    return out


def _count_subject(samples: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in samples:
        subj = str(s.get('subject', 'unknown'))
        out[subj] = out.get(subj, 0) + 1
    return out
