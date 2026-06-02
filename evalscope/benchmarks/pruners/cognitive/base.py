# Copyright (c) Alibaba, Inc. and its affiliates.
"""Base protocol and types for cognitive heuristics."""

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class CognitiveHeuristic(Protocol):
    """
    Protocol for cognitive heuristics that extract features from benchmark samples.

    Cognitive heuristics analyze sample metadata (question text, context, etc.)
    to extract rule-based features without calling LLMs. These features are used
    for clustering and diversity-based selection.
    """

    dimension_names: list[str]
    """Names of the cognitive dimensions extracted by this heuristic."""

    def extract_raw_features(self, sample: dict[str, Any]) -> dict[str, Any]:
        """
        Extract raw measurable features from a sample.

        This is Pass 1 of a two-pass approach: extract all observable features
        before computing percentile-based scores.

        Args:
            sample: Benchmark sample with metadata and model output

        Returns:
            Dictionary of raw features (continuous values, boolean flags, counts)
        """
        ...

    def compute_scores(self, samples: list[dict[str, Any]]) -> np.ndarray:
        """
        Compute cognitive dimension scores for all samples.

        This is Pass 2: compute percentile-based scores (1-5 scale) from raw features.

        Args:
            samples: List of benchmark samples

        Returns:
            Numpy array of shape (n_samples, n_dimensions) with scores in [1, 5]
        """
        ...


@dataclass(frozen=True)
class CognitiveMatrix:
    """
    Immutable container for cognitive feature matrix.

    Attributes:
        matrix: Numpy array of shape (n_samples, n_dimensions) with cognitive scores
        dimension_names: Names of the dimensions (columns) in the matrix
        sample_ids: Optional list of sample identifiers corresponding to rows
    """

    matrix: np.ndarray
    dimension_names: list[str]
    sample_ids: list[int] | None = None

    def __post_init__(self):
        """Validate matrix shape and dimensions."""
        if self.matrix.ndim != 2:
            raise ValueError(f"Matrix must be 2D, got shape {self.matrix.shape}")

        if self.matrix.shape[1] != len(self.dimension_names):
            raise ValueError(
                f"Matrix has {self.matrix.shape[1]} columns but "
                f"{len(self.dimension_names)} dimension names provided"
            )

        if self.sample_ids is not None and len(self.sample_ids) != self.matrix.shape[0]:
            raise ValueError(
                f"Matrix has {self.matrix.shape[0]} rows but "
                f"{len(self.sample_ids)} sample IDs provided"
            )

    @property
    def n_samples(self) -> int:
        """Number of samples (rows)."""
        return self.matrix.shape[0]

    @property
    def n_dimensions(self) -> int:
        """Number of cognitive dimensions (columns)."""
        return self.matrix.shape[1]
