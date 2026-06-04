# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Universal Pruned Benchmark Adapter

A generic adapter that wraps any registered evalscope benchmark and applies
the hybrid cognitive pruning pipeline.

Supports:
- Any registered benchmark (LiveCodeBench, AA-LCR, MMMU, future benchmarks)
- Dual-mode: fast path (pre-computed indices) or recompute (full pipeline)
- Auto-detection of pruning strategy based on benchmark type
- Strategy parameter overrides

Usage:
    evalscope eval --datasets pruned \\
        --dataset-args '{"base_dataset": "live_code_bench", "target_size": 100}'
"""

import json
from pathlib import Path
from typing import Any, List

import pandas as pd

from evalscope.api.benchmark import BenchmarkMeta
from evalscope.api.registry import BENCHMARK_REGISTRY, register_benchmark
from evalscope.utils.logger import get_logger

from .config import PruningConfig
from .strategy_registry import PruningStrategy, detect_strategy, get_strategy_weights

logger = get_logger()


@register_benchmark(
    BenchmarkMeta(
        name='pruned',
        pretty_name='Universal Pruned Benchmark',
        tags=[],  # Tags inherited from base benchmark
        description="""
## Universal Pruned Benchmark Adapter

A generic adapter that applies hybrid cognitive pruning to any registered evalscope benchmark.

## Usage

```bash
# Coding benchmark (LiveCodeBench)
evalscope eval --datasets pruned \\
    --dataset-args '{"base_dataset": "live_code_bench", "target_size": 100}'

# Reasoning benchmark (AA-LCR)
evalscope eval --datasets pruned \\
    --dataset-args '{"base_dataset": "aa_lcr", "target_size": 50}'

# Custom strategy override
evalscope eval --datasets pruned \\
    --dataset-args '{"base_dataset": "mmmu", "strategy": "multimodal", "target_size": 300}'
```

## Configuration

- **base_dataset** (required): Name of the benchmark to prune
- **target_size** (optional): Number of samples to select
- **prune_ratio** (optional): Fraction to keep (alternative to target_size)
- **strategy** (optional): Override auto-detected strategy ('coding', 'reasoning', 'multimodal')
- **recompute** (optional): Force full pipeline instead of using pre-computed indices
- **review_files_dir** (optional): Directory with model review files for recompute mode

## Supported Strategies

- **coding**: For benchmarks with deterministic test case judges (60% IRT + 40% diversity)
- **reasoning**: For benchmarks with noisy LLM judges (70% centrality + 30% IRT)
- **multimodal**: For benchmarks testing encoder quality
""",
        dataset_id=None,  # Inherited from base benchmark
        metric_list=[],  # Inherited from base benchmark
        few_shot_num=0,
        train_split=None,
        eval_split='test',
    )
)
class UniversalPrunedAdapter:
    """
    Universal adapter for pruned benchmarks.

    Wraps any registered evalscope benchmark and applies hybrid cognitive pruning.
    """

    def __init__(self, **kwargs):
        """
        Initialize universal pruned adapter.

        Args:
            **kwargs: Must include 'dataset_args' with 'base_dataset' field

        Raises:
            ValueError: If base_dataset is missing or invalid
        """
        self.config_dict = kwargs
        dataset_args = kwargs.get('dataset_args', {})

        # Parse pruning configuration
        try:
            self.pruning_config = PruningConfig.from_dataset_args(dataset_args)
        except ValueError as e:
            raise ValueError(f"Invalid pruning configuration: {e}")

        # Detect pruning strategy
        self.strategy = detect_strategy(
            self.pruning_config.base_dataset,
            self.pruning_config.strategy
        )

        logger.info(
            f"UniversalPrunedAdapter initialized:\n"
            f"  Base benchmark: {self.pruning_config.base_dataset}\n"
            f"  Strategy: {self.strategy.value}\n"
            f"  Target size: {self.pruning_config.target_size}\n"
            f"  Recompute: {self.pruning_config.recompute}"
        )

        # Instantiate base adapter
        self._base_adapter = self._create_base_adapter()

        # Load or compute pruned indices
        self._pruned_indices: List[int] | None = None

    def _create_base_adapter(self):
        """Create instance of base benchmark adapter.

        Returns:
            Instantiated base adapter

        Raises:
            ValueError: If base benchmark is not registered
        """
        base_dataset = self.pruning_config.base_dataset

        try:
            # Get benchmark metadata from registry
            if base_dataset not in BENCHMARK_REGISTRY:
                available = sorted(BENCHMARK_REGISTRY.keys())
                raise ValueError(
                    f"Benchmark '{base_dataset}' not registered.\n"
                    f"Available benchmarks: {available}"
                )

            benchmark_meta = BENCHMARK_REGISTRY[base_dataset]
            adapter_class = benchmark_meta.data_adapter

            # Create config for base adapter (without pruning-specific args)
            base_config = self.config_dict.copy()
            base_config['dataset_args'] = {
                k: v for k, v in base_config.get('dataset_args', {}).items()
                if k not in ['base_dataset', 'strategy', 'target_size', 'prune_ratio',
                             'recompute', 'indices_path', 'review_files_dir', 'n_clusters',
                             'random_state']
            }

            # Instantiate base adapter
            base_adapter = adapter_class(**base_config)
            logger.info(f"✓ Base adapter instantiated: {adapter_class.__name__}")

            return base_adapter

        except Exception as e:
            available = sorted(BENCHMARK_REGISTRY.keys())
            raise ValueError(
                f"Failed to instantiate base benchmark '{base_dataset}': {e}\n"
                f"Available benchmarks: {available}"
            )

    def _get_indices_path(self) -> Path:
        """Get path to pre-computed indices file.

        Returns:
            Path to indices JSON file
        """
        if self.pruning_config.indices_path:
            return self.pruning_config.indices_path

        # Default path: evalscope/benchmarks/pruned/indices/{benchmark}_pruned_indices.json
        indices_dir = Path(__file__).parent / 'indices'
        return indices_dir / f"{self.pruning_config.base_dataset}_pruned_indices.json"

    def _load_precomputed_indices(self) -> List[int] | None:
        """Load pre-computed pruned indices from file.

        Returns:
            List of indices if file exists and is valid, None otherwise
        """
        indices_path = self._get_indices_path()

        if not indices_path.exists():
            logger.info(f"No pre-computed indices found at {indices_path}")
            return None

        try:
            with open(indices_path, 'r') as f:
                data = json.load(f)

            # Validate format (support both 'indices' and 'selected_indices')
            if 'indices' in data:
                indices = data['indices']
            elif 'selected_indices' in data:
                indices = data['selected_indices']
            else:
                logger.warning(f"Invalid indices file format: missing 'indices' or 'selected_indices' field")
                return None
            metadata = data.get('metadata', {})

            logger.info(
                f"✓ Loaded pre-computed indices from {indices_path.name}:\n"
                f"  Count: {len(indices)}\n"
                f"  Strategy: {metadata.get('strategy', 'unknown')}\n"
                f"  Generated: {metadata.get('timestamp', 'unknown')}"
            )

            return indices

        except Exception as e:
            logger.warning(f"Failed to load pre-computed indices: {e}")
            return None

    def _run_pruning_pipeline(self, full_dataset: List[dict[str, Any]]) -> List[int]:
        """
        Run full pruning pipeline to compute indices.

        Args:
            full_dataset: Full dataset samples

        Returns:
            List of selected sample indices

        Raises:
            ImportError: If pruning dependencies not installed
            ValueError: If review files not found (recompute mode)
        """
        try:
            from evalscope.benchmarks.pruners import HybridCognitivePruner
        except ImportError as e:
            raise ImportError(
                f"Pruning dependencies not installed. Run: pip install -e '.[pruning]'\n"
                f"Error: {e}"
            )

        logger.info("Running full pruning pipeline (recompute mode)...")

        # Load model review scores for IRT
        if self.pruning_config.review_files_dir is None:
            raise ValueError(
                "Recompute mode requires 'review_files_dir' in dataset_args.\n"
                "Example: --dataset-args '{\"base_dataset\": \"live_code_bench\", "
                "\"recompute\": true, \"review_files_dir\": \"./Evals/Part 1/reviews\"}'"
            )

        scores_df = self._load_review_scores(
            self.pruning_config.review_files_dir,
            len(full_dataset)
        )

        # Determine target size
        target_size = self.pruning_config.target_size
        if target_size is None and self.pruning_config.prune_ratio is not None:
            target_size = int(len(full_dataset) * self.pruning_config.prune_ratio)
        elif target_size is None:
            # Default: 50% reduction
            target_size = len(full_dataset) // 2

        logger.info(f"Target size: {target_size} samples ({100 * target_size / len(full_dataset):.1f}%)")

        # Run pruning pipeline
        pruner = HybridCognitivePruner()
        result = pruner.prune(
            samples=full_dataset,
            scores_df=scores_df,
            target_size=target_size,
            strategy=self.strategy.value,
            n_clusters=self.pruning_config.n_clusters,
            random_state=self.pruning_config.random_state,
        )

        logger.info(
            f"Pruning complete:\n"
            f"  Original: {result.n_original} samples\n"
            f"  Pruned: {result.n_pruned} samples\n"
            f"  Reduction: {result.reduction_pct:.1f}%\n"
            f"  Clusters: {result.cluster_result.optimal_k}\n"
            f"  Mean Fisher info: {result.irt_result.mean_fisher_info:.3f}"
        )

        return result.selected_indices

    def _load_review_scores(self, review_files_dir: str | Path, n_samples: int) -> pd.DataFrame:
        """
        Load binary scores from model review JSONL files.

        Args:
            review_files_dir: Directory containing review files
            n_samples: Expected number of samples

        Returns:
            DataFrame with shape (n_samples, n_models)

        Raises:
            FileNotFoundError: If review files not found
            ValueError: If review files have mismatched lengths
        """
        review_dir = Path(review_files_dir)
        base_dataset = self.pruning_config.base_dataset

        # Try to find review files for this benchmark
        pattern = f"{base_dataset}__*.jsonl"
        review_files = list(review_dir.glob(pattern))

        if not review_files:
            raise FileNotFoundError(
                f"No review files found in {review_dir} matching pattern '{pattern}'\n"
                f"Expected format: {base_dataset}__<model>.jsonl"
            )

        scores_dict = {}
        logger.info(f"Loading review scores from {review_dir}...")

        for review_path in review_files:
            model_name = review_path.stem.replace(f"{base_dataset}__", "")

            scores = []
            with open(review_path, 'r') as f:
                for line in f:
                    review = json.loads(line)
                    # Try to extract score (format may vary by benchmark)
                    score_value = review.get('sample_score', {}).get('score', {}).get('value', {})

                    # Handle different score formats
                    if isinstance(score_value, dict):
                        # Try common score keys
                        score = score_value.get('acc') or score_value.get('pass') or 0
                    else:
                        score = score_value

                    scores.append(int(score))

            if len(scores) != n_samples:
                raise ValueError(
                    f"Review file {review_path.name} has {len(scores)} samples, "
                    f"expected {n_samples}"
                )

            scores_dict[model_name] = scores
            logger.info(f"  {model_name}: {len(scores)} scores, mean={sum(scores) / len(scores):.3f}")

        return pd.DataFrame(scores_dict)

    def load(self) -> List:
        """Load pruned dataset.

        Returns:
            List of pruned samples

        Raises:
            RuntimeError: If pruning fails
        """
        # Load full dataset from base adapter
        logger.info(f"Loading full dataset from base adapter...")
        full_dataset = self._base_adapter.load()
        logger.info(f"✓ Full dataset loaded: {len(full_dataset)} samples")

        # Get pruned indices (from cache, file, or recompute)
        if self._pruned_indices is None:
            if self.pruning_config.recompute:
                # Force recompute
                logger.info("Recompute mode: running full pruning pipeline...")
                self._pruned_indices = self._run_pruning_pipeline(full_dataset)
            else:
                # Try to load pre-computed indices
                self._pruned_indices = self._load_precomputed_indices()

                if self._pruned_indices is None:
                    # Fall back to recompute
                    logger.warning("Pre-computed indices not found, falling back to recompute...")
                    self._pruned_indices = self._run_pruning_pipeline(full_dataset)

        # Filter dataset to pruned indices
        pruned_dataset = [full_dataset[i] for i in self._pruned_indices if i < len(full_dataset)]

        logger.info(
            f"✓ Pruned dataset loaded: {len(pruned_dataset)} samples "
            f"({100 * (1 - len(pruned_dataset) / len(full_dataset)):.1f}% reduction)"
        )

        return pruned_dataset

    def __getattr__(self, name: str):
        """Delegate all other method calls to base adapter.

        Args:
            name: Method name

        Returns:
            Method from base adapter

        Raises:
            AttributeError: If method not found in base adapter
        """
        try:
            return getattr(self._base_adapter, name)
        except AttributeError:
            raise AttributeError(
                f"'{self.__class__.__name__}' object has no attribute '{name}' "
                f"(also not found in base adapter '{self._base_adapter.__class__.__name__}')"
            )
