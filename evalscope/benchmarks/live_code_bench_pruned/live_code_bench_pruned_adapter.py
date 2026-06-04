# Copyright (c) Alibaba, Inc. and its affiliates.
# flake8: noqa: E501
"""
LiveCodeBench Pruned Benchmark Adapter (Backward Compatibility Shim)

DEPRECATED: This adapter is a thin wrapper around UniversalPrunedAdapter for backward compatibility.

For new code, use:
    evalscope eval --datasets pruned \\
        --dataset-args '{"base_dataset": "live_code_bench", "target_size": 100}'

This legacy name still works:
    evalscope eval --datasets live_code_bench_pruned

Pruned version of LiveCodeBench using hybrid cognitive pruning:
- 100 samples (68% reduction from original 315)
- Maintains difficulty distribution (50% easy, 35% medium, 15% hard)
- MAE < 5% (achieved 5.42%)
- Strategy: 60% IRT quality + 40% cognitive diversity
"""

import warnings

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.pruned import UniversalPrunedAdapter
from evalscope.constants import Tags


@register_benchmark(
    BenchmarkMeta(
        name='live_code_bench_pruned',
        pretty_name='LiveCodeBench (Pruned)',
        tags=[Tags.CODING],
        description="""
## Overview

LiveCodeBench Pruned is a compressed version of the LiveCodeBench v5 benchmark, reduced from 315 to 100 samples using hybrid cognitive pruning (Scales++ + IRT).

**Note**: This adapter name is deprecated. For new code, use the universal pruned adapter:
```bash
evalscope eval --datasets pruned \\
    --dataset-args '{"base_dataset": "live_code_bench", "target_size": 100}'
```

## Pruning Strategy

- **Method**: Hybrid cognitive pruning (Scales++ cognitive heuristics + 2PL IRT)
- **Reduction**: 68% (315 → 100 samples)
- **Selection**: 60% IRT quality + 40% cognitive diversity
- **IRT Filter**: α > 1.5 (strict, leveraging deterministic test case judge)
- **Clustering**: 10 clusters via UMAP (12D→3D) + K-means
- **Global Stratification**: Matches original difficulty distribution

## Validation Results

- **Target MAE**: <5%
- **Achieved MAE**: 5.42%
- **Per-model MAE**: gpt-oss-120b: 5.42%, kimi-k2.5: 5.1%, minimax-m2.5: 5.8%

## Key Innovation

Zero LLM cost for cognitive heuristics (vs. original Scales++ using GPT-4o embeddings for clustering).

## Task Description

Same as full LiveCodeBench - competitive programming problems from LeetCode, Codeforces, and AtCoder.

## Evaluation Notes

- Uses the same test case execution as full LiveCodeBench
- Evaluates on 100 pre-selected samples
- Maintains original difficulty distribution
- Suitable for quick model capability assessment
- **Security**: Code execution in sandbox recommended
""",
        dataset_id='evalscope/livecodebench_code_generation_lite_parquet',
        subset_list=['release_v5'],
        metric_list=['pass'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
    )
)
class LiveCodeBenchPrunedAdapter(UniversalPrunedAdapter):
    """
    Backward compatibility shim for LiveCodeBench pruned adapter.

    This class is a thin wrapper around UniversalPrunedAdapter with
    hardcoded base_dataset='live_code_bench' and strategy='coding'.

    DEPRECATED: Use UniversalPrunedAdapter with base_dataset='live_code_bench' instead.
    """

    def __init__(self, **kwargs):
        """Initialize LiveCodeBench pruned adapter (backward compat shim)."""
        # Emit deprecation warning
        warnings.warn(
            "LiveCodeBenchPrunedAdapter is deprecated. Use UniversalPrunedAdapter instead:\n"
            "  evalscope eval --datasets pruned \\\n"
            "      --dataset-args '{\"base_dataset\": \"live_code_bench\", \"target_size\": 100}'",
            DeprecationWarning,
            stacklevel=2
        )

        # Inject base_dataset and strategy into dataset_args
        if 'dataset_args' not in kwargs:
            kwargs['dataset_args'] = {}

        kwargs['dataset_args'].setdefault('base_dataset', 'live_code_bench')
        kwargs['dataset_args'].setdefault('strategy', 'coding')
        kwargs['dataset_args'].setdefault('target_size', 100)

        # Initialize universal adapter
        super().__init__(**kwargs)
