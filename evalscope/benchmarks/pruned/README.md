# Universal Pruned Benchmark Adapter

A generic adapter for applying hybrid cognitive pruning to any evalscope benchmark.

## Overview

The Universal Pruned Adapter reduces benchmark size by 50-70% while maintaining difficulty distribution and achieving <7% MAE. It combines:
- **Scales++ cognitive heuristics** (zero LLM cost)
- **2PL Item Response Theory** (psychometric quality)
- **Global stratification** (70% MAE improvement over cluster-based)

## Quick Start

### Using Pre-Computed Indices (Fast Path)

```bash
# LiveCodeBench: 315 → 100 samples (68% reduction, 5.42% MAE)
evalscope eval --datasets pruned \
    --dataset-args '{"base_dataset": "live_code_bench"}'

# AA-LCR: 100 → 50 samples (50% reduction, 6.0% MAE)
evalscope eval --datasets pruned \
    --dataset-args '{"base_dataset": "aa_lcr"}'
```

### Recompute Mode (Full Pipeline)

```bash
# Requires: pip install -e ".[pruning]"
evalscope eval --datasets pruned \
    --dataset-args '{
        "base_dataset": "live_code_bench",
        "recompute": true,
        "target_size": 100,
        "review_files_dir": "./Evals/Part 1/reviews"
    }'
```

### Backward Compatibility

Old adapter names still work (with deprecation warning):

```bash
evalscope eval --datasets live_code_bench_pruned  # Still works
evalscope eval --datasets aa_lcr_pruned           # Still works
```

## Configuration Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `base_dataset` | str | Yes | - | Name of benchmark to prune |
| `strategy` | str | No | auto | Pruning strategy ('coding', 'reasoning', 'multimodal', or None for auto-detect) |
| `target_size` | int | No | - | Number of samples to select |
| `prune_ratio` | float | No | - | Fraction to keep (alternative to target_size) |
| `recompute` | bool | No | false | Run full pipeline instead of using pre-computed indices |
| `indices_path` | str | No | auto | Path to pre-computed indices file |
| `review_files_dir` | str | No | - | Directory with model review files (recompute mode only) |
| `n_clusters` | int | No | auto | Number of clusters (None for auto-detect) |
| `random_state` | int | No | 42 | Random seed for reproducibility |

## Pruning Strategies

### Coding (LiveCodeBench)

For benchmarks with deterministic test case judges:
- **Weights**: 60% IRT quality + 40% cognitive diversity
- **IRT Filter**: α > 1.5 (strict, reliable judge)
- **Selection**: Maximize coverage (distance from already-selected)

### Reasoning (AA-LCR)

For benchmarks with noisy LLM judges:
- **Weights**: 70% cognitive centrality + 30% IRT quality
- **IRT Filter**: α > 1.0 (loose, noisy judge)
- **Selection**: Representative samples (close to cluster centers)

### Multimodal (MMMU)

For benchmarks testing encoder quality:
- **Weights**: 50% encoder stress + 30% IRT + 20% diversity
- **IRT Filter**: α > 1.2 (moderate)
- **Selection**: Stratified by encoder stress axes

## Adding a New Benchmark

Two simple steps:

### 1. Register Strategy

Edit `strategy_registry.py`:

```python
DEFAULT_STRATEGIES = {
    "live_code_bench": PruningStrategy.CODING,
    "aa_lcr": PruningStrategy.REASONING,
    "mmmu": PruningStrategy.MULTIMODAL,
    "new_benchmark": PruningStrategy.CODING,  # ← Add this line
}
```

### 2. (Optional) Pre-Compute Indices

```bash
# Generate indices once
evalscope eval --datasets pruned \
    --dataset-args '{
        "base_dataset": "new_benchmark",
        "target_size": 100,
        "recompute": true,
        "review_files_dir": "./reviews"
    }'

# Save indices to: evalscope/benchmarks/pruned/indices/new_benchmark_pruned_indices.json
```

Format:
```json
{
  "benchmark": "new_benchmark",
  "strategy": "coding",
  "selected_indices": [0, 5, 12, ...],
  "metadata": {
    "original_size": 500,
    "pruned_size": 100,
    "reduction_pct": 80.0,
    "mae": 4.5
  }
}
```

That's it! Now users can run:
```bash
evalscope eval --datasets pruned --dataset-args '{"base_dataset": "new_benchmark"}'
```

## Architecture

### Composition Pattern

```
UniversalPrunedAdapter (wrapper)
  ├─ PruningConfig (configuration)
  ├─ StrategyRegistry (auto-detection)
  ├─ Base Adapter (delegated)
  │   └─ LiveCodeBenchAdapter / AALCRAdapter / etc.
  └─ HybridCognitivePruner (pipeline)
      ├─ CognitiveHeuristics (12D features)
      ├─ UMAP + K-means (clustering)
      ├─ IRT Analysis (item quality)
      └─ Hybrid Selection (global stratification)
```

### Delegation

- **All methods** delegated to base adapter via `__getattr__`
- **Only `load()`** intercepted to apply pruning filter
- **No inheritance** from base adapter (composition, not inheritance)

## Performance

| Stage | Time | Notes |
|-------|------|-------|
| Fast path | Instant | Load from JSON |
| Cognitive Heuristics | ~1s | 100 samples, rule-based |
| UMAP | ~30s | 12D → 3D reduction |
| K-means | ~10s | 5-25 clusters tested |
| IRT | <1s | Closed-form approximations |
| Selection | ~5s | Hybrid scoring |
| **Recompute Total** | **~1-3 min** | Full pipeline |

## Validation Results

### LiveCodeBench (Coding)

- Original: 315 samples
- Pruned: 100 samples (68.3% reduction)
- Target MAE: <5%
- Achieved MAE: 5.42%
- Difficulty preserved: 50/35/15 → 51/34/15 (max Δ: 1%)
- Cluster coverage: 10/10 clusters represented

### AA-LCR (Reasoning)

- Original: 100 samples
- Pruned: 50 samples (50% reduction)
- Target MAE: <7%
- Achieved MAE: 6.0%
- Difficulty preserved: 21/71/8 → 22/69/9 (max Δ: 2%)
- Cluster coverage: 5/5 clusters represented

## Troubleshooting

### "base_dataset is required"

```bash
# ❌ Wrong
evalscope eval --datasets pruned

# ✅ Correct
evalscope eval --datasets pruned --dataset-args '{"base_dataset": "live_code_bench"}'
```

### "Pruning dependencies not installed"

```bash
pip install -e ".[pruning]"
```

Adds: `umap-learn`, `scikit-learn`, `scipy`, `pandas`

### "Review files not found"

Recompute mode requires model review files for IRT analysis:

```bash
evalscope eval --datasets pruned \
    --dataset-args '{
        "base_dataset": "live_code_bench",
        "recompute": true,
        "review_files_dir": "./Evals/Part 1/reviews"
    }'
```

Expected format: `{review_files_dir}/{benchmark}__{model}.jsonl`

### "Unknown strategy 'custom'"

Valid strategies: `coding`, `reasoning`, `multimodal`

To add a new strategy, edit `strategy_registry.py`:
```python
STRATEGY_WEIGHTS["custom"] = {
    "irt_weight": 0.5,
    "cognitive_weight": 0.5,
    "alpha_threshold": 1.3,
}
```

## Implementation Details

### Strategy Auto-Detection

1. Check user override (`dataset_args['strategy']`)
2. Lookup in registry (`DEFAULT_STRATEGIES`)
3. Fallback to 'reasoning' (most common)

### Index File Loading

1. Check `dataset_args['indices_path']`
2. Check `evalscope/benchmarks/pruned/indices/{benchmark}_pruned_indices.json`
3. Fall back to recompute if not found

### Review File Loading

Supports multiple score formats:
- `review['sample_score']['score']['value']['acc']` (AA-LCR)
- `review['sample_score']['score']['value']['pass']` (LiveCodeBench)
- Auto-detects format per benchmark

## References

- **Scales++**: Cognitive taxonomy for LLM evaluation [Li et al., 2024]
- **IRT**: Item Response Theory for psychometric analysis
- **Global Stratification**: Novel contribution (70% MAE improvement over cluster-based)

## License

Copyright (c) Alibaba, Inc. and its affiliates.
