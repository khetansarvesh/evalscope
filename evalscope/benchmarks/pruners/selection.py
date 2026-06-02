# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Hybrid Selection with Global Stratified Sampling

Implements the final selection step combining:
1. Cognitive clustering (diverse coverage of cognitive dimensions)
2. IRT quality metrics (discrimination + Fisher information)
3. Global stratified sampling (match full benchmark difficulty distribution)

Two strategies:
- Reasoning: 70% cognitive centrality + 30% IRT (noisy LLM judge)
- Coding: 60% IRT quality + 40% cognitive diversity (deterministic tests)

Key innovation: Global stratification ensures pruned set matches full benchmark
difficulty distribution, avoiding over-sampling of hard problems (70% MAE improvement).
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from evalscope.utils.logger import get_logger

logger = get_logger()


# ============================================================================
# Result Types
# ============================================================================


@dataclass(frozen=True)
class SelectionResult:
    """
    Hybrid selection result.

    Attributes:
        selected_indices: List of selected sample indices
        difficulty_distribution: Dict mapping difficulty tier to count
        cluster_distribution: Dict mapping cluster_id to count
        irt_stats: Dict with discrimination_mean, difficulty_mean, fisher_mean
    """

    selected_indices: list[int]
    difficulty_distribution: dict[str, int]
    cluster_distribution: dict[int, int]
    irt_stats: dict[str, float]


# ============================================================================
# Difficulty Categorization
# ============================================================================


def categorize_difficulty(mean_score: float) -> str:
    """
    Categorize sample difficulty based on mean score across models.

    Args:
        mean_score: Mean binary score (0-1) across all models

    Returns:
        'easy' (≥0.67), 'medium' (0.33-0.67), or 'hard' (<0.33)
    """
    if mean_score >= 0.67:
        return 'easy'
    elif mean_score >= 0.33:
        return 'medium'
    else:
        return 'hard'


def analyze_difficulty_distribution(irt_params: pd.DataFrame) -> dict[str, int]:
    """
    Analyze difficulty distribution in full benchmark.

    Args:
        irt_params: DataFrame with 'mean_score' column

    Returns:
        Dictionary mapping difficulty tier to sample count
    """
    difficulty_categories = irt_params['mean_score'].apply(categorize_difficulty)

    distribution = {
        'easy': int((difficulty_categories == 'easy').sum()),
        'medium': int((difficulty_categories == 'medium').sum()),
        'hard': int((difficulty_categories == 'hard').sum()),
    }

    total = sum(distribution.values())
    logger.info(
        f"Full benchmark difficulty distribution:\n"
        f"  Easy (≥0.67):   {distribution['easy']:3d} samples ({100 * distribution['easy'] / total:.1f}%)\n"
        f"  Medium (0.33-0.67): {distribution['medium']:3d} samples ({100 * distribution['medium'] / total:.1f}%)\n"
        f"  Hard (<0.33):   {distribution['hard']:3d} samples ({100 * distribution['hard'] / total:.1f}%)"
    )

    return distribution


def allocate_samples_by_difficulty(target_size: int, full_distribution: dict[str, int]) -> dict[str, int]:
    """
    Allocate target samples proportionally to match full benchmark difficulty distribution.

    Args:
        target_size: Total number of samples to select
        full_distribution: Dictionary from analyze_difficulty_distribution()

    Returns:
        Dictionary mapping difficulty tier to allocated count
    """
    total_full = sum(full_distribution.values())

    # Proportional allocation
    allocation = {}
    for difficulty in ['easy', 'medium', 'hard']:
        count = full_distribution[difficulty]
        if count == 0:
            allocation[difficulty] = 0
            continue
        proportion = count / total_full
        allocated = int(np.round(target_size * proportion))
        allocation[difficulty] = max(1, allocated)  # At least 1 if tier exists

    # Adjust to exactly match target_size
    total_allocated = sum(allocation.values())
    if total_allocated != target_size:
        # Adjust the largest tier
        largest_tier = max(allocation, key=allocation.get)
        allocation[largest_tier] += target_size - total_allocated

    logger.info(
        f"Target allocation (to match difficulty distribution):\n"
        + "\n".join(
            [
                f"  {difficulty.capitalize()}: {allocation[difficulty]:2d}/{target_size} samples "
                f"({100 * allocation[difficulty] / target_size:.1f}%) "
                f"[target: {100 * full_distribution[difficulty] / total_full:.1f}%]"
                for difficulty in ['easy', 'medium', 'hard']
            ]
        )
    )

    return allocation


# ============================================================================
# Diversity and Centrality Metrics
# ============================================================================


def compute_diversity_bonus(
    cognitive_matrix: np.ndarray, candidate_indices: np.ndarray, selected_indices: list[int]
) -> np.ndarray:
    """
    Compute diversity bonus: reward samples far from already-selected samples.

    Used in coding strategy to encourage cognitive diversity.

    Args:
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        candidate_indices: Indices of candidates to score
        selected_indices: Indices of already-selected samples

    Returns:
        Array of diversity scores (0-1, higher = more diverse)
    """
    if len(selected_indices) == 0:
        return np.ones(len(candidate_indices))

    candidate_vectors = cognitive_matrix[candidate_indices]
    selected_vectors = cognitive_matrix[selected_indices]

    distances = cdist(candidate_vectors, selected_vectors, metric='euclidean')
    min_distances = distances.min(axis=1)

    if min_distances.max() > 0:
        diversity_scores = min_distances / min_distances.max()
    else:
        diversity_scores = np.ones(len(candidate_indices))

    return diversity_scores


def compute_distance_to_centroid(
    cognitive_matrix: np.ndarray, sample_indices: np.ndarray, cluster_centroid: np.ndarray
) -> np.ndarray:
    """
    Compute Euclidean distance from samples to cluster centroid in 12D space.

    Used in reasoning strategy for cognitive centrality scoring.

    Args:
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        sample_indices: Indices of samples to score
        cluster_centroid: (12,) cluster centroid in cognitive space

    Returns:
        Array of distances
    """
    sample_vectors = cognitive_matrix[sample_indices]
    centroid = np.array(cluster_centroid).reshape(1, -1)

    distances = cdist(sample_vectors, centroid, metric='euclidean').flatten()

    return distances


# ============================================================================
# Coding Strategy (60% IRT + 40% Diversity)
# ============================================================================


def select_from_difficulty_tier_coding(
    difficulty: str,
    n_select: int,
    irt_params: pd.DataFrame,
    cluster_assignments: np.ndarray,
    cognitive_matrix: np.ndarray,
    already_selected: list[int],
    irt_weight: float = 0.6,
    cognitive_weight: float = 0.4,
) -> list[int]:
    """
    Select samples from a difficulty tier for CODING (uses diversity bonus).

    Strategy:
    1. Filter all samples in this difficulty tier
    2. Allocate samples proportionally to cluster sizes within tier
    3. Within each cluster: 60% IRT quality + 40% cognitive diversity

    Args:
        difficulty: 'easy', 'medium', or 'hard'
        n_select: Number of samples to select from this tier
        irt_params: DataFrame with IRT parameters (needs 'mean_score', 'discrimination', 'fisher_information')
        cluster_assignments: Array of cluster IDs for each sample
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        already_selected: List of already-selected sample indices
        irt_weight: Weight for IRT quality (default 0.6)
        cognitive_weight: Weight for diversity (default 0.4)

    Returns:
        List of selected sample indices from this tier
    """
    # Add difficulty category to IRT params
    irt_params = irt_params.copy()
    irt_params['difficulty_category'] = irt_params['mean_score'].apply(categorize_difficulty)

    # Get all samples in this difficulty tier
    tier_mask = irt_params['difficulty_category'] == difficulty
    tier_indices = irt_params[tier_mask].index.values

    if len(tier_indices) == 0:
        logger.warning(f"No samples in {difficulty} tier!")
        return []

    logger.info(f"{difficulty.upper()} tier: {len(tier_indices)} samples available, selecting {n_select}")

    # Determine cluster distribution within this tier
    tier_clusters = cluster_assignments[tier_indices]
    unique_clusters, cluster_counts = np.unique(tier_clusters, return_counts=True)

    # Allocate samples proportionally to cluster sizes within tier
    cluster_allocation = {}
    total_in_tier = len(tier_indices)

    for cluster_id, count in zip(unique_clusters, cluster_counts):
        proportion = count / total_in_tier
        allocated = max(1, int(np.round(n_select * proportion)))
        cluster_allocation[int(cluster_id)] = min(allocated, count)

    # Adjust to exactly match n_select (see hybrid_selection.py:201-219)
    total_allocated = sum(cluster_allocation.values())
    if total_allocated > n_select:
        # Reduce from largest clusters
        for cluster_id in sorted(cluster_allocation, key=cluster_allocation.get, reverse=True):
            if cluster_allocation[cluster_id] > 1:
                reduction = min(cluster_allocation[cluster_id] - 1, total_allocated - n_select)
                cluster_allocation[cluster_id] -= reduction
                total_allocated -= reduction
                if total_allocated == n_select:
                    break
    elif total_allocated < n_select:
        # Add to largest clusters
        for cluster_id in sorted(cluster_allocation, key=cluster_allocation.get, reverse=True):
            max_in_cluster = cluster_counts[list(unique_clusters).index(cluster_id)]
            if cluster_allocation[cluster_id] < max_in_cluster:
                addition = min(max_in_cluster - cluster_allocation[cluster_id], n_select - total_allocated)
                cluster_allocation[cluster_id] += addition
                total_allocated += addition
                if total_allocated == n_select:
                    break

    logger.debug(f"Cluster allocation: {cluster_allocation}")

    # Select from each cluster
    selected_samples = []

    for cluster_id, n_cluster in cluster_allocation.items():
        if n_cluster == 0:
            continue

        # Get samples in this difficulty tier AND this cluster
        cluster_mask = cluster_assignments == cluster_id
        tier_cluster_mask = tier_mask & pd.Series(cluster_mask, index=irt_params.index)
        tier_cluster_indices = irt_params[tier_cluster_mask].index.values
        tier_cluster_irt = irt_params[tier_cluster_mask]

        if len(tier_cluster_indices) == 0:
            continue

        # Limit to available
        n_cluster = min(n_cluster, len(tier_cluster_indices))

        # Compute IRT quality
        irt_quality = tier_cluster_irt['discrimination'].values * tier_cluster_irt['fisher_information'].values

        # Normalize
        if irt_quality.max() > 0:
            irt_quality_norm = irt_quality / irt_quality.max()
        else:
            irt_quality_norm = np.ones(len(irt_quality))

        # Compute cognitive diversity
        diversity_bonus = compute_diversity_bonus(cognitive_matrix, tier_cluster_indices, already_selected + selected_samples)

        # Hybrid score
        hybrid_scores = irt_weight * irt_quality_norm + cognitive_weight * diversity_bonus

        # Select top N
        top_n_indices = np.argsort(hybrid_scores)[-n_cluster:][::-1]
        cluster_selected = tier_cluster_indices[top_n_indices].tolist()

        selected_samples.extend(cluster_selected)

    return selected_samples


def select_samples_coding(
    target_size: int,
    irt_params: pd.DataFrame,
    cluster_assignments: np.ndarray,
    cognitive_matrix: np.ndarray,
    irt_weight: float = 0.6,
    cognitive_weight: float = 0.4,
) -> list[int]:
    """
    Perform hybrid selection for CODING benchmarks (deterministic test cases).

    Strategy: Global stratified sampling with 60% IRT quality + 40% diversity.

    Args:
        target_size: Total number of samples to select
        irt_params: DataFrame with IRT parameters
        cluster_assignments: Array of cluster IDs
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        irt_weight: Weight for IRT quality (default 0.6)
        cognitive_weight: Weight for diversity (default 0.4)

    Returns:
        List of selected sample indices (sorted)
    """
    logger.info(
        f"Hybrid selection: CODING strategy\n"
        f"  Strategy: Match difficulty distribution, ensure cluster diversity\n"
        f"  Weights: {int(100 * irt_weight)}% IRT quality + {int(100 * cognitive_weight)}% cognitive diversity\n"
        f"  Target: {target_size} samples"
    )

    # Step 1: Analyze full benchmark difficulty distribution
    full_distribution = analyze_difficulty_distribution(irt_params)

    # Step 2: Allocate samples to match distribution
    difficulty_allocation = allocate_samples_by_difficulty(target_size, full_distribution)

    # Step 3: Select from each difficulty tier
    logger.info("Selecting samples by difficulty tier...")

    selected_samples = []

    for difficulty in ['easy', 'medium', 'hard']:
        n_select = difficulty_allocation[difficulty]

        if n_select > 0:
            tier_selected = select_from_difficulty_tier_coding(
                difficulty,
                n_select,
                irt_params.copy(),
                cluster_assignments,
                cognitive_matrix,
                selected_samples,
                irt_weight=irt_weight,
                cognitive_weight=cognitive_weight,
            )
            selected_samples.extend(tier_selected)
            logger.info(f"Selected {len(tier_selected)} from {difficulty} tier (total: {len(selected_samples)})")

    return sorted(selected_samples)


# ============================================================================
# Reasoning Strategy (70% Centrality + 30% IRT)
# ============================================================================


def select_from_difficulty_tier_reasoning(
    difficulty: str,
    n_select: int,
    irt_params: pd.DataFrame,
    cluster_assignments: np.ndarray,
    cognitive_matrix: np.ndarray,
    cluster_profiles: dict[str, dict[str, Any]],
    already_selected: list[int],
    cognitive_weight: float = 0.7,
    irt_weight: float = 0.3,
) -> list[int]:
    """
    Select samples from a difficulty tier for REASONING (uses cognitive centrality).

    Key differences from coding:
    - Uses cognitive centrality (distance to cluster centroid) instead of diversity
    - Looser IRT filter (α > 1.0 vs 1.5) due to noisy LLM judge
    - Higher cognitive weight (70% vs 40%)

    Args:
        difficulty: 'easy', 'medium', or 'hard'
        n_select: Number of samples to select from this tier
        irt_params: DataFrame with IRT parameters
        cluster_assignments: Array of cluster IDs
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        cluster_profiles: Dictionary mapping cluster_id (str) to profile dict with 'mean_cognitive_scores'
        already_selected: List of already-selected indices (for compatibility, not used in reasoning)
        cognitive_weight: Weight for cognitive centrality (default 0.7)
        irt_weight: Weight for IRT quality (default 0.3)

    Returns:
        List of selected sample indices from this tier
    """
    # Add difficulty category
    irt_params = irt_params.copy()
    irt_params['difficulty_category'] = irt_params['mean_score'].apply(categorize_difficulty)

    # Get all samples in this difficulty tier
    tier_mask = irt_params['difficulty_category'] == difficulty
    tier_indices = irt_params[tier_mask].index.values

    if len(tier_indices) == 0:
        logger.warning(f"No samples in {difficulty} tier!")
        return []

    logger.info(f"{difficulty.upper()} tier: {len(tier_indices)} samples available, selecting {n_select}")

    # Determine cluster distribution within this tier
    tier_clusters = cluster_assignments[tier_indices]
    unique_clusters, cluster_counts = np.unique(tier_clusters, return_counts=True)

    # Allocate samples proportionally to cluster sizes within tier
    cluster_allocation = {}
    total_in_tier = len(tier_indices)

    for cluster_id, count in zip(unique_clusters, cluster_counts):
        proportion = count / total_in_tier
        allocated = max(1, int(np.round(n_select * proportion)))
        cluster_allocation[int(cluster_id)] = min(allocated, count)

    # Adjust to exactly match n_select
    total_allocated = sum(cluster_allocation.values())
    if total_allocated > n_select:
        for cluster_id in sorted(cluster_allocation, key=cluster_allocation.get, reverse=True):
            if cluster_allocation[cluster_id] > 1:
                reduction = min(cluster_allocation[cluster_id] - 1, total_allocated - n_select)
                cluster_allocation[cluster_id] -= reduction
                total_allocated -= reduction
                if total_allocated == n_select:
                    break
    elif total_allocated < n_select:
        for cluster_id in sorted(cluster_allocation, key=cluster_allocation.get, reverse=True):
            max_in_cluster = cluster_counts[list(unique_clusters).index(cluster_id)]
            if cluster_allocation[cluster_id] < max_in_cluster:
                addition = min(max_in_cluster - cluster_allocation[cluster_id], n_select - total_allocated)
                cluster_allocation[cluster_id] += addition
                total_allocated += addition
                if total_allocated == n_select:
                    break

    logger.debug(f"Cluster allocation: {cluster_allocation}")

    # Select from each cluster
    selected_samples = []

    for cluster_id, n_cluster in cluster_allocation.items():
        if n_cluster == 0:
            continue

        # Get samples in this difficulty tier AND this cluster
        cluster_mask = cluster_assignments == cluster_id
        tier_cluster_mask = tier_mask & pd.Series(cluster_mask, index=irt_params.index)
        tier_cluster_indices = irt_params[tier_cluster_mask].index.values
        tier_cluster_irt = irt_params[tier_cluster_mask]

        if len(tier_cluster_indices) == 0:
            continue

        # Light IRT filter for reasoning (allow more samples due to noisy judge)
        candidates_mask_series = (tier_cluster_irt['discrimination'] > 1.0) | (tier_cluster_irt['score_variance'] > 0.1)

        if candidates_mask_series.sum() == 0:
            candidates_mask_bool = np.ones(len(tier_cluster_indices), dtype=bool)
        else:
            candidates_mask_bool = candidates_mask_series.values

        tier_candidate_indices = tier_cluster_indices[candidates_mask_bool]
        tier_candidate_irt = tier_cluster_irt[candidates_mask_bool]

        if len(tier_candidate_indices) == 0:
            continue

        # Limit to available
        n_cluster = min(n_cluster, len(tier_candidate_indices))

        # Compute cognitive centrality (closer to cluster centroid = better)
        cluster_centroid = np.array(cluster_profiles[str(cluster_id)]['mean_cognitive_scores'])
        distances = compute_distance_to_centroid(cognitive_matrix, tier_candidate_indices, cluster_centroid)

        centrality = 1 / (distances + 0.1)

        # Normalize
        if centrality.max() > 0:
            centrality_norm = centrality / centrality.max()
        else:
            centrality_norm = np.ones(len(centrality))

        # Compute IRT quality
        irt_quality = tier_candidate_irt['discrimination'].values * tier_candidate_irt['fisher_information'].values

        # Normalize
        if irt_quality.max() > 0:
            irt_quality_norm = irt_quality / irt_quality.max()
        else:
            irt_quality_norm = np.ones(len(irt_quality))

        # Hybrid score (70% cognitive centrality, 30% IRT)
        hybrid_scores = cognitive_weight * centrality_norm + irt_weight * irt_quality_norm

        # Select top N
        top_n_indices = np.argsort(hybrid_scores)[-n_cluster:][::-1]
        cluster_selected = tier_candidate_indices[top_n_indices].tolist()

        selected_samples.extend(cluster_selected)

    return selected_samples


def select_samples_reasoning(
    target_size: int,
    irt_params: pd.DataFrame,
    cluster_assignments: np.ndarray,
    cognitive_matrix: np.ndarray,
    cluster_profiles: dict[str, dict[str, Any]],
    cognitive_weight: float = 0.7,
    irt_weight: float = 0.3,
) -> list[int]:
    """
    Perform hybrid selection for REASONING benchmarks (noisy LLM judge).

    Strategy: Global stratified sampling with 70% cognitive centrality + 30% IRT.

    Args:
        target_size: Total number of samples to select
        irt_params: DataFrame with IRT parameters
        cluster_assignments: Array of cluster IDs
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        cluster_profiles: Dictionary mapping cluster_id (str) to profile dict
        cognitive_weight: Weight for cognitive centrality (default 0.7)
        irt_weight: Weight for IRT quality (default 0.3)

    Returns:
        List of selected sample indices (sorted)
    """
    logger.info(
        f"Hybrid selection: REASONING strategy\n"
        f"  Strategy: Match difficulty distribution, prioritize cognitive centrality\n"
        f"  Weights: {int(100 * cognitive_weight)}% cognitive centrality + {int(100 * irt_weight)}% IRT quality\n"
        f"  Target: {target_size} samples"
    )

    # Step 1: Analyze full benchmark difficulty distribution and allocate
    full_distribution = analyze_difficulty_distribution(irt_params)
    difficulty_allocation = allocate_samples_by_difficulty(target_size, full_distribution)

    # Step 2: Select from each difficulty tier
    logger.info("Selecting samples by difficulty tier...")

    selected_samples = []

    for difficulty in ['easy', 'medium', 'hard']:
        n_select = difficulty_allocation[difficulty]

        if n_select > 0:
            tier_selected = select_from_difficulty_tier_reasoning(
                difficulty,
                n_select,
                irt_params.copy(),
                cluster_assignments,
                cognitive_matrix,
                cluster_profiles,
                selected_samples,
                cognitive_weight=cognitive_weight,
                irt_weight=irt_weight,
            )
            selected_samples.extend(tier_selected)
            logger.info(f"Selected {len(tier_selected)} from {difficulty} tier (total: {len(selected_samples)})")

    return sorted(selected_samples)


# ============================================================================
# Analysis and Main API
# ============================================================================


def analyze_selection(
    selected_indices: list[int], irt_params: pd.DataFrame, cluster_assignments: np.ndarray
) -> dict[str, Any]:
    """
    Analyze properties of selected samples.

    Args:
        selected_indices: List of selected sample indices
        irt_params: DataFrame with IRT parameters
        cluster_assignments: Array of cluster IDs

    Returns:
        Dictionary with cluster_distribution, difficulty_distribution, and irt_stats
    """
    # Cluster distribution
    selected_clusters = cluster_assignments[selected_indices]
    cluster_counts_series = pd.Series(selected_clusters).value_counts()
    cluster_distribution = {int(k): int(v) for k, v in cluster_counts_series.items()}

    # IRT statistics
    selected_irt = irt_params.iloc[selected_indices]

    irt_stats = {
        'discrimination_mean': float(selected_irt['discrimination'].mean()),
        'difficulty_mean': float(selected_irt['difficulty'].mean()),
        'fisher_mean': float(selected_irt['fisher_information'].mean()),
        'unanimous_count': int(selected_irt['is_unanimous'].sum()),
    }

    # Difficulty distribution
    selected_irt_copy = selected_irt.copy()
    selected_irt_copy['difficulty_category'] = selected_irt_copy['mean_score'].apply(categorize_difficulty)
    difficulty_counts = selected_irt_copy['difficulty_category'].value_counts()

    difficulty_distribution = {
        'easy': int(difficulty_counts.get('easy', 0)),
        'medium': int(difficulty_counts.get('medium', 0)),
        'hard': int(difficulty_counts.get('hard', 0)),
    }

    # Compare to full benchmark
    full_irt_copy = irt_params.copy()
    full_irt_copy['difficulty_category'] = full_irt_copy['mean_score'].apply(categorize_difficulty)
    full_counts = full_irt_copy['difficulty_category'].value_counts()

    logger.info(
        f"Selection analysis:\n"
        f"  Cluster distribution: {cluster_distribution}\n"
        f"  IRT stats: discrimination={irt_stats['discrimination_mean']:.3f}, "
        f"difficulty={irt_stats['difficulty_mean']:.3f}, "
        f"fisher={irt_stats['fisher_mean']:.3f}\n"
        f"  Difficulty distribution comparison:\n"
        + "\n".join(
            [
                f"    {diff.capitalize():<8} | Selected: {100 * difficulty_distribution[diff] / len(selected_indices):6.1f}% "
                f"| Full: {100 * full_counts.get(diff, 0) / len(irt_params):4.1f}%"
                for diff in ['easy', 'medium', 'hard']
            ]
        )
    )

    return {
        'cluster_distribution': cluster_distribution,
        'difficulty_distribution': difficulty_distribution,
        'irt_stats': irt_stats,
    }


def select_samples(
    target_size: int,
    strategy: str,
    irt_params: pd.DataFrame,
    cluster_assignments: np.ndarray,
    cognitive_matrix: np.ndarray,
    cluster_profiles: dict[str, dict[str, Any]] | None = None,
) -> SelectionResult:
    """
    Perform hybrid selection using specified strategy.

    Args:
        target_size: Total number of samples to select
        strategy: 'reasoning' or 'coding'
        irt_params: DataFrame with IRT parameters (needs columns: mean_score,
            discrimination, fisher_information, is_unanimous)
        cluster_assignments: Array of cluster IDs for each sample
        cognitive_matrix: (n_samples, 12) cognitive feature matrix
        cluster_profiles: Required for 'reasoning', dict mapping cluster_id (str)
            to profile dict with 'mean_cognitive_scores'

    Returns:
        SelectionResult with selected indices and analysis

    Raises:
        ValueError: If strategy is invalid or cluster_profiles missing for reasoning
    """
    if strategy not in ['reasoning', 'coding']:
        raise ValueError(f"Invalid strategy: {strategy}. Must be 'reasoning' or 'coding'")

    if strategy == 'reasoning' and cluster_profiles is None:
        raise ValueError("cluster_profiles is required for reasoning strategy")

    logger.info(f"Starting hybrid selection: {target_size} samples, strategy={strategy}")

    # Perform selection
    if strategy == 'reasoning':
        selected_indices = select_samples_reasoning(
            target_size, irt_params, cluster_assignments, cognitive_matrix, cluster_profiles
        )
    else:  # coding
        selected_indices = select_samples_coding(target_size, irt_params, cluster_assignments, cognitive_matrix)

    # Analyze
    analysis = analyze_selection(selected_indices, irt_params, cluster_assignments)

    logger.info(f"✓ Selection complete: {len(selected_indices)} samples selected")

    return SelectionResult(
        selected_indices=selected_indices,
        difficulty_distribution=analysis['difficulty_distribution'],
        cluster_distribution=analysis['cluster_distribution'],
        irt_stats=analysis['irt_stats'],
    )
