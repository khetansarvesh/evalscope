# Copyright (c) Alibaba, Inc. and its affiliates.
"""
UMAP Dimensionality Reduction + K-means Clustering

Implements cognitive similarity clustering for benchmark pruning:
- UMAP: Reduce cognitive matrix from 12D → 3D
- K-means: Cluster samples by cognitive similarity
- Analysis: Profile each cluster by dominant cognitive dimensions
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from evalscope.utils.logger import get_logger

logger = get_logger()


# ============================================================================
# Result Types
# ============================================================================


@dataclass(frozen=True)
class ClusterProfile:
    """
    Profile of a single cluster.

    Attributes:
        cluster_id: Numeric cluster identifier
        label: Human-readable label (e.g., "Cluster 0: multi_hop + synthesis")
        size: Number of samples in this cluster
        centroid_3d: Cluster centroid in UMAP 3D space
        dominant_dimensions: Top 3 cognitive dimensions by mean score
        mean_cognitive_scores: Mean score for each cognitive dimension
        std_cognitive_scores: Std deviation for each cognitive dimension
    """

    cluster_id: int
    label: str
    size: int
    centroid_3d: list[float]
    dominant_dimensions: list[dict[str, Any]]
    mean_cognitive_scores: list[float]
    std_cognitive_scores: list[float]


@dataclass(frozen=True)
class ClusterResult:
    """
    Complete clustering result.

    Attributes:
        embeddings_3d: UMAP-reduced embeddings, shape (n_samples, 3)
        labels: Cluster assignment for each sample
        profiles: Dictionary mapping cluster_id (str) to ClusterProfile
        optimal_k: Number of clusters
        inertia: Final K-means inertia
        silhouette: Silhouette coefficient
    """

    embeddings_3d: np.ndarray
    labels: np.ndarray
    profiles: dict[str, ClusterProfile]
    optimal_k: int
    inertia: float
    silhouette: float


# ============================================================================
# UMAP Dimensionality Reduction
# ============================================================================


def reduce_dimensionality(cognitive_matrix: np.ndarray, random_state: int = 42) -> np.ndarray:
    """
    Reduce cognitive matrix from 12D → 3D using UMAP.

    Args:
        cognitive_matrix: (n_samples, 12) array of cognitive scores
        random_state: Random seed for reproducibility

    Returns:
        (n_samples, 3) array of UMAP embeddings

    Raises:
        ImportError: If UMAP is not installed (requires pruning extra)
    """
    try:
        from umap import UMAP
    except ImportError:
        raise ImportError(
            "UMAP is required for clustering. Install with: pip install -e '.[pruning]'\n"
            "Or: pip install umap-learn"
        )

    logger.info(f"Applying UMAP dimensionality reduction ({cognitive_matrix.shape[0]} samples, 12 → 3 dims)...")

    reducer = UMAP(
        n_components=3, random_state=random_state, metric='euclidean', n_neighbors=15, min_dist=0.1, verbose=False
    )

    embeddings_3d = reducer.fit_transform(cognitive_matrix)

    logger.info(f"✓ UMAP complete: {cognitive_matrix.shape} → {embeddings_3d.shape}")
    return embeddings_3d


# ============================================================================
# K-means Clustering
# ============================================================================


def determine_optimal_k(embeddings_3d: np.ndarray, k_range: range | None = None) -> tuple[int, list, list]:
    """
    Determine optimal number of clusters using elbow method and silhouette score.

    Args:
        embeddings_3d: (n_samples, 3) UMAP embeddings
        k_range: Range of k values to test (default: 5 to 25)

    Returns:
        Tuple of (optimal_k, inertias, silhouette_scores)
    """
    if k_range is None:
        k_range = range(5, min(26, embeddings_3d.shape[0] // 3))

    logger.info(f"Testing k = {k_range.start} to {k_range.stop - 1} clusters...")

    inertias = []
    silhouette_scores_list = []

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(embeddings_3d)

        inertias.append(kmeans.inertia_)

        # Silhouette score (skip k=1)
        if k > 1:
            silhouette = silhouette_score(embeddings_3d, kmeans.labels_)
            silhouette_scores_list.append(silhouette)
        else:
            silhouette_scores_list.append(0)

        if k % 5 == 0:
            logger.info(f"  k={k:2d}: inertia={kmeans.inertia_:.2f}, silhouette={silhouette_scores_list[-1]:.3f}")

    # Find elbow using rate of change
    inertia_diffs = np.diff(inertias)
    elbow_k = k_range.start + int(np.argmax(inertia_diffs < -5)) + 1  # First big drop

    # Find best silhouette
    best_silhouette_k = k_range.start + int(np.argmax(silhouette_scores_list))

    logger.info(f"Elbow method suggests: k={elbow_k}")
    logger.info(f"Best silhouette score at: k={best_silhouette_k}")

    # Use silhouette score as primary, elbow as sanity check
    optimal_k = best_silhouette_k

    return optimal_k, inertias, silhouette_scores_list


def perform_clustering(embeddings_3d: np.ndarray, k: int, random_state: int = 42) -> KMeans:
    """
    Perform K-means clustering on UMAP embeddings.

    Args:
        embeddings_3d: (n_samples, 3) UMAP embeddings
        k: Number of clusters
        random_state: Random seed

    Returns:
        Fitted KMeans model
    """
    logger.info(f"Performing K-means clustering with k={k}...")

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=20)
    kmeans.fit(embeddings_3d)

    logger.info(f"✓ Clustering complete: {len(np.unique(kmeans.labels_))} clusters")

    return kmeans


# ============================================================================
# Cluster Analysis
# ============================================================================


def analyze_clusters(
    cognitive_matrix: np.ndarray,
    dimension_names: list[str],
    cluster_labels: np.ndarray,
    embeddings_3d: np.ndarray,
) -> dict[str, ClusterProfile]:
    """
    Analyze each cluster's characteristics.

    Args:
        cognitive_matrix: (n_samples, 12) cognitive scores
        dimension_names: Names of the 12 cognitive dimensions
        cluster_labels: (n_samples,) cluster assignments
        embeddings_3d: (n_samples, 3) UMAP embeddings

    Returns:
        Dictionary mapping cluster_id (str) to ClusterProfile
    """
    logger.info("Analyzing cluster profiles...")

    n_clusters = len(np.unique(cluster_labels))
    cluster_profiles = {}

    for cluster_id in range(n_clusters):
        # Get samples in this cluster
        mask = cluster_labels == cluster_id
        cluster_samples = cognitive_matrix[mask]
        cluster_embeddings = embeddings_3d[mask]

        # Compute statistics
        cluster_size = cluster_samples.shape[0]
        mean_scores = cluster_samples.mean(axis=0)
        std_scores = cluster_samples.std(axis=0)

        # Find dominant dimensions (top 3 by mean score)
        top_dim_indices = np.argsort(mean_scores)[-3:][::-1]
        dominant_dimensions = [
            {'name': dimension_names[idx], 'mean': float(mean_scores[idx]), 'std': float(std_scores[idx])}
            for idx in top_dim_indices
        ]

        # Compute centroid in UMAP space
        centroid = cluster_embeddings.mean(axis=0)

        # Generate cluster label
        top_dim_names = [dimension_names[idx] for idx in top_dim_indices]
        cluster_label = f"Cluster {cluster_id}: {' + '.join(top_dim_names[:2])}"

        profile = ClusterProfile(
            cluster_id=cluster_id,
            label=cluster_label,
            size=int(cluster_size),
            centroid_3d=centroid.tolist(),
            dominant_dimensions=dominant_dimensions,
            mean_cognitive_scores=mean_scores.tolist(),
            std_cognitive_scores=std_scores.tolist(),
        )

        cluster_profiles[str(cluster_id)] = profile

        logger.info(f"  {cluster_label}: {cluster_size} samples")

    return cluster_profiles


# ============================================================================
# Main Clustering Pipeline
# ============================================================================


def cluster_cognitive_matrix(
    cognitive_matrix: np.ndarray,
    dimension_names: list[str],
    n_clusters: int | None = None,
    random_state: int = 42,
) -> ClusterResult:
    """
    Complete clustering pipeline: UMAP + K-means + analysis.

    Args:
        cognitive_matrix: (n_samples, 12) cognitive scores
        dimension_names: Names of the 12 cognitive dimensions
        n_clusters: Number of clusters (if None, will determine optimal k)
        random_state: Random seed for reproducibility

    Returns:
        ClusterResult with embeddings, labels, and profiles
    """
    logger.info(f"Starting clustering pipeline on {cognitive_matrix.shape[0]} samples...")

    # Step 1: UMAP dimensionality reduction
    embeddings_3d = reduce_dimensionality(cognitive_matrix, random_state=random_state)

    # Step 2: Determine optimal k (if not specified)
    if n_clusters is None:
        optimal_k, _, _ = determine_optimal_k(embeddings_3d)
    else:
        optimal_k = n_clusters

    # Step 3: Perform clustering
    kmeans = perform_clustering(embeddings_3d, optimal_k, random_state=random_state)

    # Step 4: Analyze clusters
    cluster_profiles = analyze_clusters(cognitive_matrix, dimension_names, kmeans.labels_, embeddings_3d)

    # Step 5: Compute final silhouette score
    silhouette = silhouette_score(embeddings_3d, kmeans.labels_)

    logger.info(f"✓ Clustering complete: {optimal_k} clusters, silhouette={silhouette:.3f}")

    return ClusterResult(
        embeddings_3d=embeddings_3d,
        labels=kmeans.labels_,
        profiles=cluster_profiles,
        optimal_k=optimal_k,
        inertia=kmeans.inertia_,
        silhouette=silhouette,
    )
