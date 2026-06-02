# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Hybrid Cognitive Pruning Pipeline

Main orchestrator for the complete pruning pipeline:
1. Cognitive Heuristics: Extract 12-dimensional cognitive features
2. UMAP + K-means: Cluster samples by cognitive similarity
3. IRT Analysis: Estimate item discrimination and difficulty
4. Hybrid Selection: Combine cognitive + IRT for final selection

Usage:
    from evalscope.benchmarks.pruners import HybridCognitivePruner

    pruner = HybridCognitivePruner()
    result = pruner.prune(
        samples=prediction_samples,
        target_size=100,
        strategy='coding'  # or 'reasoning'
    )

    selected_indices = result.selected_indices
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from evalscope.utils.logger import get_logger

from .clustering import ClusterResult, cluster_cognitive_matrix
from .cognitive import CodingCognitiveHeuristic, CognitiveMatrix, ReasoningCognitiveHeuristic
from .irt_analysis import IRTResult, analyze_irt
from .selection import SelectionResult, select_samples

logger = get_logger()


# ============================================================================
# Result Types
# ============================================================================


@dataclass(frozen=True)
class PruningResult:
    """
    Complete pruning result.

    Attributes:
        selected_indices: List of selected sample indices
        cognitive_matrix: CognitiveMatrix with 12D cognitive features
        cluster_result: ClusterResult with UMAP embeddings and cluster profiles
        irt_result: IRTResult with item parameters and model abilities
        selection_result: SelectionResult with final selection and analysis
        n_original: Original number of samples
        n_pruned: Number of samples after pruning
        reduction_pct: Percentage reduction (0-100)
    """

    selected_indices: list[int]
    cognitive_matrix: CognitiveMatrix
    cluster_result: ClusterResult
    irt_result: IRTResult
    selection_result: SelectionResult
    n_original: int
    n_pruned: int
    reduction_pct: float


# ============================================================================
# Pruning Pipeline
# ============================================================================


class HybridCognitivePruner:
    """
    Hybrid cognitive pruning for benchmark compression.

    Combines Scales++ cognitive heuristics with IRT-based discrimination analysis
    to select the most informative subset of samples.

    Supports two strategies:
    - 'reasoning': For noisy LLM judges (70% cognitive centrality + 30% IRT)
    - 'coding': For deterministic test cases (60% IRT quality + 40% cognitive diversity)
    """

    def __init__(self):
        """Initialize pruner with heuristics for both benchmark types."""
        self.reasoning_heuristic = ReasoningCognitiveHeuristic()
        self.coding_heuristic = CodingCognitiveHeuristic()

    def prune(
        self,
        samples: list[dict[str, Any]],
        scores_df: pd.DataFrame,
        target_size: int,
        strategy: str,
        n_clusters: int | None = None,
        random_state: int = 42,
    ) -> PruningResult:
        """
        Run complete pruning pipeline.

        Args:
            samples: List of prediction samples with metadata and model_output
                For reasoning: AA-LCR format with 'question', 'data_source_urls', etc.
                For coding: LiveCodeBench format with 'problem', 'test_code', etc.
            scores_df: (n_samples, n_models) binary response matrix for IRT
                Each column is a model, each row is a sample
                Values are 0 (incorrect) or 1 (correct)
            target_size: Number of samples to select
            strategy: 'reasoning' or 'coding'
            n_clusters: Number of clusters (if None, will determine optimal k)
            random_state: Random seed for reproducibility

        Returns:
            PruningResult with selected indices and all intermediate results

        Raises:
            ValueError: If strategy is invalid or inputs are malformed
        """
        if strategy not in ['reasoning', 'coding']:
            raise ValueError(f"Invalid strategy: {strategy}. Must be 'reasoning' or 'coding'")

        if len(samples) != len(scores_df):
            raise ValueError(f"samples ({len(samples)}) and scores_df ({len(scores_df)}) must have same length")

        if target_size > len(samples):
            raise ValueError(f"target_size ({target_size}) cannot exceed number of samples ({len(samples)})")

        n_original = len(samples)

        logger.info(
            f"Starting pruning pipeline:\n"
            f"  Samples: {n_original}\n"
            f"  Target: {target_size}\n"
            f"  Strategy: {strategy}\n"
            f"  Reduction: {100 * (1 - target_size / n_original):.1f}%"
        )

        # ========================================================================
        # Step 1: Cognitive Heuristics
        # ========================================================================
        logger.info("=" * 80)
        logger.info("STEP 1: COGNITIVE HEURISTICS")
        logger.info("=" * 80)

        heuristic = self.reasoning_heuristic if strategy == 'reasoning' else self.coding_heuristic
        cognitive_scores = heuristic.compute_scores(samples)

        cognitive_matrix = CognitiveMatrix(
            matrix=cognitive_scores,
            dimension_names=heuristic.dimension_names,
            sample_ids=list(range(len(samples))),
        )

        logger.info(f"✓ Cognitive matrix: {cognitive_matrix.matrix.shape}")

        # ========================================================================
        # Step 2: UMAP + K-means Clustering
        # ========================================================================
        logger.info("=" * 80)
        logger.info("STEP 2: UMAP + K-MEANS CLUSTERING")
        logger.info("=" * 80)

        cluster_result = cluster_cognitive_matrix(
            cognitive_matrix.matrix,
            cognitive_matrix.dimension_names,
            n_clusters=n_clusters,
            random_state=random_state,
        )

        logger.info(
            f"✓ Clustering: {cluster_result.optimal_k} clusters, "
            f"silhouette={cluster_result.silhouette:.3f}"
        )

        # ========================================================================
        # Step 3: IRT Analysis
        # ========================================================================
        logger.info("=" * 80)
        logger.info("STEP 3: IRT ANALYSIS")
        logger.info("=" * 80)

        irt_result = analyze_irt(scores_df)

        logger.info(
            f"✓ IRT analysis: mean discrimination={irt_result.item_params_df['discrimination'].mean():.3f}, "
            f"mean Fisher info={irt_result.mean_fisher_info:.3f}"
        )

        # ========================================================================
        # Step 4: Hybrid Selection
        # ========================================================================
        logger.info("=" * 80)
        logger.info("STEP 4: HYBRID SELECTION")
        logger.info("=" * 80)

        # Convert cluster_result.profiles keys to strings for compatibility
        cluster_profiles_dict = {k: v.__dict__ for k, v in cluster_result.profiles.items()}

        selection_result = select_samples(
            target_size=target_size,
            strategy=strategy,
            irt_params=irt_result.item_params_df,
            cluster_assignments=cluster_result.labels,
            cognitive_matrix=cognitive_matrix.matrix,
            cluster_profiles=cluster_profiles_dict if strategy == 'reasoning' else None,
        )

        logger.info(f"✓ Selection: {len(selection_result.selected_indices)} samples")

        # ========================================================================
        # Final Result
        # ========================================================================
        n_pruned = len(selection_result.selected_indices)
        reduction_pct = 100 * (1 - n_pruned / n_original)

        logger.info("=" * 80)
        logger.info("PRUNING COMPLETE")
        logger.info("=" * 80)
        logger.info(
            f"✓ Original: {n_original} samples\n"
            f"✓ Pruned: {n_pruned} samples\n"
            f"✓ Reduction: {reduction_pct:.1f}%\n"
            f"✓ Difficulty preserved: {selection_result.difficulty_distribution}\n"
            f"✓ Cluster coverage: {len(selection_result.cluster_distribution)}/{cluster_result.optimal_k} clusters"
        )

        return PruningResult(
            selected_indices=selection_result.selected_indices,
            cognitive_matrix=cognitive_matrix,
            cluster_result=cluster_result,
            irt_result=irt_result,
            selection_result=selection_result,
            n_original=n_original,
            n_pruned=n_pruned,
            reduction_pct=reduction_pct,
        )

    def prune_reasoning(
        self,
        samples: list[dict[str, Any]],
        scores_df: pd.DataFrame,
        target_size: int,
        n_clusters: int | None = None,
        random_state: int = 42,
    ) -> PruningResult:
        """
        Convenience method for reasoning benchmarks (AA-LCR).

        Uses 70% cognitive centrality + 30% IRT quality.

        Args:
            samples: List of AA-LCR prediction samples
            scores_df: Binary response matrix for IRT
            target_size: Number of samples to select
            n_clusters: Number of clusters (optional)
            random_state: Random seed

        Returns:
            PruningResult
        """
        return self.prune(samples, scores_df, target_size, strategy='reasoning', n_clusters=n_clusters, random_state=random_state)

    def prune_coding(
        self,
        samples: list[dict[str, Any]],
        scores_df: pd.DataFrame,
        target_size: int,
        n_clusters: int | None = None,
        random_state: int = 42,
    ) -> PruningResult:
        """
        Convenience method for coding benchmarks (LiveCodeBench).

        Uses 60% IRT quality + 40% cognitive diversity.

        Args:
            samples: List of LiveCodeBench prediction samples
            scores_df: Binary response matrix for IRT
            target_size: Number of samples to select
            n_clusters: Number of clusters (optional)
            random_state: Random seed

        Returns:
            PruningResult
        """
        return self.prune(samples, scores_df, target_size, strategy='coding', n_clusters=n_clusters, random_state=random_state)
