# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Configuration for universal pruned benchmark adapter.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PruningConfig:
    """Configuration for benchmark pruning.

    Attributes:
        base_dataset: Name of the base benchmark to prune (e.g., 'live_code_bench', 'aa_lcr')
        strategy: Pruning strategy to use ('coding', 'reasoning', 'multimodal', or None for auto-detect)
        target_size: Number of samples to select (mutually exclusive with prune_ratio)
        prune_ratio: Fraction of samples to keep (mutually exclusive with target_size)
        recompute: If True, run full pruning pipeline; if False, use pre-computed indices
        indices_path: Path to pre-computed indices file (auto-detected if None)
        review_files_dir: Directory containing model review files for IRT analysis (recompute mode only)
        n_clusters: Number of clusters for K-means (None for auto-detect)
        random_state: Random seed for reproducibility
        kwargs: Additional strategy-specific parameters
    """
    base_dataset: str
    strategy: str | None = None  # None = auto-detect
    target_size: int | None = None
    prune_ratio: float | None = None
    recompute: bool = False
    indices_path: Path | None = None
    review_files_dir: str | Path | None = None
    n_clusters: int | None = None
    random_state: int = 42
    kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Validate configuration."""
        if not self.base_dataset:
            raise ValueError("base_dataset is required")

        # Validate mutually exclusive sizing params
        if self.target_size is not None and self.prune_ratio is not None:
            raise ValueError("target_size and prune_ratio are mutually exclusive")

        if self.prune_ratio is not None:
            if not 0.0 < self.prune_ratio < 1.0:
                raise ValueError(f"prune_ratio must be in (0, 1), got {self.prune_ratio}")

        if self.target_size is not None:
            if self.target_size <= 0:
                raise ValueError(f"target_size must be positive, got {self.target_size}")

        # Convert paths to Path objects
        if self.indices_path and not isinstance(self.indices_path, Path):
            self.indices_path = Path(self.indices_path)

        if self.review_files_dir and not isinstance(self.review_files_dir, Path):
            self.review_files_dir = Path(self.review_files_dir)

    @classmethod
    def from_dataset_args(cls, dataset_args: dict[str, Any]) -> 'PruningConfig':
        """Create PruningConfig from dataset_args dict.

        Args:
            dataset_args: Dictionary of dataset arguments from CLI/API

        Returns:
            PruningConfig instance

        Raises:
            ValueError: If required fields are missing
        """
        if 'base_dataset' not in dataset_args:
            raise ValueError(
                "dataset_args must contain 'base_dataset' for universal pruned adapter.\n"
                "Example: --dataset-args '{\"base_dataset\": \"live_code_bench\", \"target_size\": 100}'"
            )

        # Extract known fields
        known_fields = {
            'base_dataset', 'strategy', 'target_size', 'prune_ratio', 'recompute',
            'indices_path', 'review_files_dir', 'n_clusters', 'random_state'
        }

        config_kwargs = {k: v for k, v in dataset_args.items() if k in known_fields}
        extra_kwargs = {k: v for k, v in dataset_args.items() if k not in known_fields}

        if extra_kwargs:
            config_kwargs['kwargs'] = extra_kwargs

        return cls(**config_kwargs)
