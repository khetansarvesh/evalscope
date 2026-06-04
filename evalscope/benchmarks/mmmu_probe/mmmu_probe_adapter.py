# Copyright (c) Alibaba, Inc. and its affiliates.
"""MMMU encoder-stress probe benchmark adapter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from evalscope.api.benchmark import BenchmarkMeta, VisionLanguageAdapter
from evalscope.api.dataset import DatasetDict, MemoryDataset, Sample
from evalscope.api.evaluator import TaskState
from evalscope.api.messages import ChatMessageUser
from evalscope.api.messages.content import ContentImage, ContentText
from evalscope.api.registry import register_benchmark
from evalscope.constants import Tags
from evalscope.utils.logger import get_logger

from .config import ProbeConfig
from .data_loader import IMAGE_DATA_URI_RE, load_mmmu_eval_dataset
from .probe_generator import generate_probe_variants

logger = get_logger()

DEFAULT_INDICES = Path(__file__).resolve().parent / 'data' / 'mmmu_probe_indices.json'


@register_benchmark(
    BenchmarkMeta(
        name='mmmu_probe',
        pretty_name='MMMU Encoder Probe',
        tags=[Tags.MULTI_MODAL, Tags.KNOWLEDGE, Tags.QA],
        description="""
## Overview

MMMU Encoder Probe selects ~300 vision-critical MMMU questions stratified across
five encoder-stress axes and emits probe variants (baseline, OCR stress, spatial
precision, degraded images) to surface image-encoder degradation via black-box APIs.

## Usage

```bash
evalscope eval --model your-vlm --datasets mmmu_probe \\
  --dataset-args '{
    "data_dir": "./Evals/MMMU",
    "indices_path": "./task_2_solution/mmmu_bench/indices/mmmu_probe_indices.json",
    "probe_types": ["baseline", "degraded_blur"]
  }'
```
""",
        dataset_id='mmmu_probe',
        subset_list=['default'],
        metric_list=['acc'],
        eval_split='default',
        extra_params={
            'data_dir': {
                'type': 'str',
                'description': 'Path to Evals/MMMU directory (predictions + reviews JSONL).',
                'value': './Evals/MMMU',
            },
            'indices_path': {
                'type': 'str',
                'description': 'Precomputed probe indices JSON (default: mmmu_probe/data/mmmu_probe_indices.json).',
                'value': str(DEFAULT_INDICES),
            },
            'probe_types': {
                'type': 'list[str]',
                'description': 'Probe variants to emit (baseline, ocr_stress, degraded_blur, ...).',
                'value': None,
            },
        },
    )
)
class MMMUProbeAdapter(VisionLanguageAdapter):
    """Loads pruned MMMU probe set from Evals/MMMU JSONL + precomputed indices."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._records: list[dict[str, Any]] | None = None

    @property
    def data_dir(self) -> str:
        return str(self.extra_params.get('data_dir') or './Evals/MMMU')

    @property
    def indices_path(self) -> Path:
        return Path(self.extra_params.get('indices_path') or DEFAULT_INDICES)

    @property
    def probe_types(self) -> list[str] | None:
        raw = self.extra_params.get('probe_types')
        if raw is None:
            return None
        if isinstance(raw, str):
            return [p.strip() for p in raw.split(',') if p.strip()]
        return list(raw)

    def load(self) -> Tuple[DatasetDict, Optional[DatasetDict]]:
        indices = self._load_indices()
        selected = set(indices.get('selected_indices', []))
        all_samples = {s.global_index: s.to_dict() for s in load_mmmu_eval_dataset(self.data_dir)}

        config = ProbeConfig(target_size=len(selected))
        if self.probe_types:
            config.probe_types = tuple(self.probe_types)

        records: list[dict[str, Any]] = []
        for gid in indices.get('selected_indices', []):
            sample = all_samples.get(int(gid))
            if not sample:
                continue
            meta = next(
                (m for m in indices.get('samples', []) if m.get('global_index') == int(gid)),
                {},
            )
            sample['stress_axis'] = meta.get('stress_axis') or sample.get('stress_axis')
            variants = generate_probe_variants(sample, config)
            records.extend(variants)

        self._records = records
        samples = [self.record_to_sample(r) for r in records]
        dataset = MemoryDataset(samples=samples, name='mmmu_probe', location=str(self.indices_path))
        dataset.reindex()
        self.test_dataset = DatasetDict({'default': dataset})
        self.fewshot_dataset = None
        logger.info(f'Loaded MMMU probe dataset: {len(samples)} probe items')
        return self.test_dataset, None

    def _load_indices(self) -> dict[str, Any]:
        path = self.indices_path
        if not path.exists():
            raise FileNotFoundError(
                f'MMMU probe indices not found at {path}. '
                f'Run MMMUProbePipeline to build indices, or checkout evalscope with bundled mmmu_probe/data/mmmu_probe_indices.json.'
            )
        return json.loads(path.read_text())

    def record_to_sample(self, record: Dict[str, Any]) -> Sample:
        messages = record.get('messages') or []
        content_parts: list = []
        for msg in messages:
            raw = msg.get('content', '')
            if isinstance(raw, str):
                image_map = {}
                idx = 1
                for match in IMAGE_DATA_URI_RE.finditer(raw):
                    image_map[idx] = f'data:image/png;base64,{match.group(1)}'
                    idx += 1
                text_without_images = IMAGE_DATA_URI_RE.sub('', raw).strip()
                content_parts.extend(self._parse_text_with_images(text_without_images, image_map))
            elif isinstance(raw, list):
                for part in raw:
                    if isinstance(part, dict) and part.get('type') == 'image_url':
                        url = part.get('image_url', {}).get('url', '')
                        if url:
                            content_parts.append(ContentImage(image=url))
                    elif isinstance(part, dict) and part.get('type') == 'text':
                        content_parts.append(ContentText(text=str(part.get('text', ''))))

        metadata = {
            'global_index': record.get('global_index'),
            'subject': record.get('subject'),
            'stress_axis': record.get('stress_axis'),
            'probe_type': record.get('probe_type'),
        }
        return Sample(
            input=[ChatMessageUser(content=content_parts)],
            target=str(record.get('target', '')),
            metadata=metadata,
        )

    def extract_answer(self, prediction: str, task_state: TaskState) -> str:
        import re

        matches = re.findall(r'ANSWER:\s*([A-Ja-j])', prediction)
        if matches:
            return matches[-1].upper()
        match = re.search(r'\b([A-J])\b', prediction)
        if match:
            return match.group(1).upper()
        return prediction.strip()
