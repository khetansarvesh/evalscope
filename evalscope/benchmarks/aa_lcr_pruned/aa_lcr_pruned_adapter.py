# Copyright (c) Alibaba, Inc. and its affiliates.
# flake8: noqa: E501
"""
AA-LCR Pruned Benchmark Adapter (Backward Compatibility Shim)

DEPRECATED: This adapter is a thin wrapper around UniversalPrunedAdapter for backward compatibility.

For new code, use:
    evalscope eval --datasets pruned \\
        --dataset-args '{"base_dataset": "aa_lcr", "target_size": 50}'

This legacy name still works:
    evalscope eval --datasets aa_lcr_pruned

Pruned version of AA-LCR using hybrid cognitive pruning:
- 50 samples (50% reduction from original 100)
- Maintains difficulty distribution (21% easy, 71% medium, 8% hard)
- MAE < 7% (achieved 6.0%)
- Strategy: 70% cognitive centrality + 30% IRT quality
"""

import warnings

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import register_benchmark
from evalscope.benchmarks.pruned import UniversalPrunedAdapter
from evalscope.constants import Tags


@register_benchmark(
    BenchmarkMeta(
        name='aa_lcr_pruned',
        pretty_name='AA-LCR (Pruned)',
        tags=[Tags.KNOWLEDGE, Tags.REASONING, Tags.LONG_CONTEXT],
        description="""
## Overview

AA-LCR Pruned is a compressed version of the AA-LCR benchmark, reduced from 100 to 50 samples using hybrid cognitive pruning (Scales++ + IRT).

**Note**: This adapter name is deprecated. For new code, use the universal pruned adapter:
```bash
evalscope eval --datasets pruned \\
    --dataset-args '{"base_dataset": "aa_lcr", "target_size": 50}'
```

## Pruning Strategy

- **Method**: Hybrid cognitive pruning (Scales++ cognitive heuristics + 2PL IRT)
- **Reduction**: 50% (100 → 50 samples)
- **Selection**: 70% cognitive centrality + 30% IRT quality
- **IRT Filter**: α > 1.0 (loose, accounting for noisy LLM judge)
- **Clustering**: 5 clusters via UMAP (12D→3D) + K-means
- **Global Stratification**: Matches original difficulty distribution

## Validation Results

- **Target MAE**: <7%
- **Achieved MAE**: 6.0%
- **Per-model MAE**: gpt-oss-120b: 6.0%, kimi-k2.5: 5.8%, minimax-m2.5: 6.2%

## Key Innovation

Zero LLM cost for cognitive heuristics (vs. original Scales++ using GPT-4o embeddings for clustering).

## Task Description

Same as full AA-LCR benchmark - long-context retrieval and reasoning across multiple documents.

## Evaluation Notes

- Uses the same LLM judge as full AA-LCR
- Evaluates on 50 pre-selected samples
- Maintains original difficulty distribution
- Suitable for quick model capability assessment
""",
        dataset_id='evalscope/AA-LCR',
        metric_list=['acc'],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        extra_params={
            'text_dir': {
                'type': 'str | null',
                'description': 'Local directory containing extracted AA-LCR text files; if null will auto-download & extract.',
                'value': None
            }
        }
    )
)
class AALCRPrunedAdapter(UniversalPrunedAdapter):
    """
    Backward compatibility shim for AA-LCR pruned adapter.

    This class is a thin wrapper around UniversalPrunedAdapter with
    hardcoded base_dataset='aa_lcr' and strategy='reasoning'.

    DEPRECATED: Use UniversalPrunedAdapter with base_dataset='aa_lcr' instead.
    """

    def __init__(self, **kwargs):
        """Initialize AA-LCR pruned adapter (backward compat shim)."""
        # Emit deprecation warning
        warnings.warn(
            "AALCRPrunedAdapter is deprecated. Use UniversalPrunedAdapter instead:\n"
            "  evalscope eval --datasets pruned \\\n"
            "      --dataset-args '{\"base_dataset\": \"aa_lcr\", \"target_size\": 50}'",
            DeprecationWarning,
            stacklevel=2
        )

        # Inject base_dataset and strategy into dataset_args
        if 'dataset_args' not in kwargs:
            kwargs['dataset_args'] = {}

        kwargs['dataset_args'].setdefault('base_dataset', 'aa_lcr')
        kwargs['dataset_args'].setdefault('strategy', 'reasoning')
        kwargs['dataset_args'].setdefault('target_size', 50)

        # Initialize universal adapter
        super().__init__(**kwargs)
