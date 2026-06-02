# Copyright (c) Alibaba, Inc. and its affiliates.
"""
IRT (Item Response Theory) Analysis

Implements 2PL (Two-Parameter Logistic) IRT model for benchmark pruning:
- Discrimination (α): How well an item differentiates between models
- Difficulty (β): How hard the item is (lower = easier)
- Fisher Information: Optimal informativeness metric

LIMITATIONS:
- Standard IRT requires 100+ respondents; we have only 3 models
- Uses empirical closed-form approximations instead of MLE/MCMC
- Discrimination estimated from score variance (not latent trait modeling)
- Difficulty estimated from mean score logit (not maximum likelihood)

Despite approximations, provides useful quality signal for hybrid selection.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from evalscope.utils.logger import get_logger

logger = get_logger()


# ============================================================================
# Result Types
# ============================================================================


@dataclass(frozen=True)
class IRTResult:
    """
    IRT analysis result.

    Attributes:
        item_params_df: DataFrame with IRT parameters per sample
            Columns: sample_index, difficulty, discrimination, mean_score,
                     score_variance, fisher_information, is_unanimous
        model_abilities: Dictionary mapping model name to ability (θ)
        mean_fisher_info: Mean Fisher information across items
    """

    item_params_df: pd.DataFrame
    model_abilities: dict[str, float]
    mean_fisher_info: float


# ============================================================================
# IRT Model Fitting
# ============================================================================


def fit_irt_2pl_simple(scores_df: pd.DataFrame) -> dict[str, Any]:
    """
    Fit a simplified 2PL IRT model using closed-form approximations.

    With only 3 models, we use empirical approximations instead of MLE:
    - Discrimination (α): Based on score variance across models
    - Difficulty (β): Based on mean score (logit transform)
    - Model ability (θ): Based on overall accuracy

    Args:
        scores_df: (n_samples, n_models) binary response matrix

    Returns:
        Dictionary with keys:
            - 'item_params': DataFrame with [sample_index, difficulty,
              discrimination, mean_score, score_variance]
            - 'model_abilities': dict mapping model name to theta
    """
    logger.info("Fitting 2PL IRT model using empirical approximations (3-model limitation)...")

    n_samples, n_models = scores_df.shape

    # ========================================================================
    # Step 1: Estimate model abilities (θ) from overall accuracy
    # ========================================================================
    model_abilities = {}
    for model in scores_df.columns:
        accuracy = scores_df[model].mean()
        # Logit transform: θ ≈ logit(accuracy)
        # Add small epsilon to avoid log(0) or log(1)
        accuracy_clipped = np.clip(accuracy, 0.01, 0.99)
        theta = float(np.log(accuracy_clipped / (1 - accuracy_clipped)))
        model_abilities[model] = theta

    logger.info(f"Model abilities (θ): {model_abilities}")

    # ========================================================================
    # Step 2: Estimate item parameters (α, β) for each sample
    # ========================================================================
    item_params = []

    for idx in range(n_samples):
        scores = scores_df.iloc[idx].values

        # Difficulty (β): inverse of mean score (logit transform)
        mean_score = float(np.mean(scores))
        mean_score_clipped = np.clip(mean_score, 0.01, 0.99)
        difficulty = float(-np.log(mean_score_clipped / (1 - mean_score_clipped)))

        # Discrimination (α): based on score variance
        # High variance → discriminates well between models
        # Low variance → all models agree (weak discriminator)
        score_variance = float(np.var(scores))

        # Map variance to discrimination:
        # - variance = 0 (all agree) → α = 0.5 (weak)
        # - variance = 0.25 (maximal for binary) → α = 2.5 (strong)
        discrimination = 0.5 + 8 * score_variance  # Linear mapping

        item_params.append(
            {
                'sample_index': idx,
                'difficulty': difficulty,
                'discrimination': discrimination,
                'mean_score': mean_score,
                'score_variance': score_variance,
            }
        )

    item_params_df = pd.DataFrame(item_params)

    logger.info(
        f"Item parameter statistics:\n"
        f"  Difficulty (β): mean={item_params_df['difficulty'].mean():.3f}, "
        f"std={item_params_df['difficulty'].std():.3f}, "
        f"range=[{item_params_df['difficulty'].min():.3f}, {item_params_df['difficulty'].max():.3f}]\n"
        f"  Discrimination (α): mean={item_params_df['discrimination'].mean():.3f}, "
        f"std={item_params_df['discrimination'].std():.3f}, "
        f"range=[{item_params_df['discrimination'].min():.3f}, {item_params_df['discrimination'].max():.3f}]"
    )

    return {'item_params': item_params_df, 'model_abilities': model_abilities}


def compute_fisher_information(item_params_df: pd.DataFrame, model_abilities: dict[str, float]) -> pd.DataFrame:
    """
    Compute Fisher information for each item.

    Fisher information I(θ) = α² * P(θ) * (1 - P(θ))
    where P(θ) = 1 / (1 + exp(-α(θ - β)))

    Computed at mean model ability.

    Args:
        item_params_df: DataFrame with 'discrimination' and 'difficulty' columns
        model_abilities: Dictionary mapping model name to ability (θ)

    Returns:
        Updated DataFrame with 'fisher_information' column added
    """
    logger.info("Computing Fisher information...")

    # Mean ability across models
    theta_mean = float(np.mean(list(model_abilities.values())))

    fisher_info = []

    for _, row in item_params_df.iterrows():
        alpha = row['discrimination']
        beta = row['difficulty']

        # Probability at mean ability
        p = 1 / (1 + np.exp(-alpha * (theta_mean - beta)))

        # Fisher information
        info = float(alpha**2 * p * (1 - p))

        fisher_info.append(info)

    # Create a copy to avoid SettingWithCopyWarning
    result_df = item_params_df.copy()
    result_df['fisher_information'] = fisher_info

    logger.info(
        f"Fisher information: mean={np.mean(fisher_info):.3f}, "
        f"range=[{np.min(fisher_info):.3f}, {np.max(fisher_info):.3f}]"
    )

    return result_df


def identify_uninformative_samples(item_params_df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag samples with zero variance (all models agree).

    Unanimous samples have weak discrimination and should be deprioritized
    in pruning selection.

    Args:
        item_params_df: DataFrame with 'score_variance' column

    Returns:
        Updated DataFrame with 'is_unanimous' column added
    """
    unanimous = item_params_df['score_variance'] == 0

    n_unanimous = unanimous.sum()
    n_total = len(item_params_df)

    logger.info(
        f"Uninformative samples (all models agree): {n_unanimous}/{n_total} "
        f"({100 * n_unanimous / n_total:.1f}%)"
    )

    if n_unanimous > 0:
        logger.info("  These samples have weak discrimination and should be deprioritized")

    # Create a copy to avoid SettingWithCopyWarning
    result_df = item_params_df.copy()
    result_df['is_unanimous'] = unanimous

    return result_df


# ============================================================================
# Main IRT Analysis Pipeline
# ============================================================================


def analyze_irt(scores_df: pd.DataFrame) -> IRTResult:
    """
    Complete IRT analysis pipeline.

    Args:
        scores_df: (n_samples, n_models) binary response matrix
            Each column is a model, each row is a sample
            Values are 0 (incorrect) or 1 (correct)

    Returns:
        IRTResult with item parameters, model abilities, and Fisher info

    Raises:
        ValueError: If scores_df is not binary or has invalid shape
    """
    if scores_df.empty:
        raise ValueError("scores_df cannot be empty")

    if scores_df.shape[1] < 2:
        raise ValueError("scores_df must have at least 2 models (columns)")

    # Validate binary scores
    if not np.all(np.isin(scores_df.values, [0, 1])):
        raise ValueError("scores_df must contain only binary values (0 or 1)")

    logger.info(f"Starting IRT analysis on {scores_df.shape[0]} samples × {scores_df.shape[1]} models...")

    # Step 1: Fit 2PL IRT model
    irt_results = fit_irt_2pl_simple(scores_df)

    # Step 2: Compute Fisher information
    item_params_df = compute_fisher_information(irt_results['item_params'], irt_results['model_abilities'])

    # Step 3: Identify uninformative samples
    item_params_df = identify_uninformative_samples(item_params_df)

    # Compute summary statistics
    mean_fisher_info = float(item_params_df['fisher_information'].mean())

    logger.info(
        f"✓ IRT analysis complete:\n"
        f"  Mean discrimination (α): {item_params_df['discrimination'].mean():.3f}\n"
        f"  Mean difficulty (β): {item_params_df['difficulty'].mean():.3f}\n"
        f"  Mean Fisher information: {mean_fisher_info:.3f}\n"
        f"  Uninformative samples: {item_params_df['is_unanimous'].sum()}/{len(item_params_df)}"
    )

    return IRTResult(
        item_params_df=item_params_df, model_abilities=irt_results['model_abilities'], mean_fisher_info=mean_fisher_info
    )
