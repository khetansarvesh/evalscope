# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Strategy registry for pruning parameter auto-detection.
"""

from enum import Enum
from typing import Any


class PruningStrategy(str, Enum):
    """Pruning strategy types."""
    CODING = "coding"
    REASONING = "reasoning"
    MULTIMODAL = "multimodal"


# Default strategy weights per pruning type
STRATEGY_WEIGHTS = {
    PruningStrategy.CODING: {
        "irt_weight": 0.6,
        "cognitive_weight": 0.4,  # diversity weight for coding
        "alpha_threshold": 1.5,
        "selection_mode": "diversity",  # Select samples far from already-selected (maximize coverage)
        "description": "For coding benchmarks with deterministic test case judges"
    },
    PruningStrategy.REASONING: {
        "cognitive_weight": 0.7,  # centrality weight for reasoning
        "irt_weight": 0.3,
        "alpha_threshold": 1.0,
        "selection_mode": "centrality",  # Select samples close to cluster center (most representative)
        "description": "For reasoning benchmarks with noisy LLM judges"
    },
    PruningStrategy.MULTIMODAL: {
        "encoder_stress_weight": 0.5,
        "irt_weight": 0.3,
        "cognitive_weight": 0.2,
        "alpha_threshold": 1.2,
        "selection_mode": "diversity",
        "description": "For multimodal benchmarks testing encoder quality"
    }
}

# Default strategy mapping per benchmark
DEFAULT_STRATEGIES = {
    "live_code_bench": PruningStrategy.CODING,
    "aa_lcr": PruningStrategy.REASONING,
    "mmmu": PruningStrategy.MULTIMODAL,
    # Future benchmarks can be added here
}


def detect_strategy(base_dataset: str, user_override: str | None = None) -> PruningStrategy:
    """Auto-detect pruning strategy for a benchmark.

    Args:
        base_dataset: Name of the base benchmark
        user_override: User-specified strategy (takes precedence)

    Returns:
        PruningStrategy enum value

    Raises:
        ValueError: If strategy is unknown
    """
    # User override takes precedence
    if user_override:
        try:
            return PruningStrategy(user_override)
        except ValueError:
            valid_strategies = [s.value for s in PruningStrategy]
            raise ValueError(
                f"Unknown strategy '{user_override}'. Valid strategies: {valid_strategies}"
            )

    # Lookup in registry
    if base_dataset in DEFAULT_STRATEGIES:
        return DEFAULT_STRATEGIES[base_dataset]

    # Heuristic fallback: check benchmark metadata
    # Most benchmarks are reasoning-type, so default to reasoning
    return PruningStrategy.REASONING


def get_strategy_weights(strategy: PruningStrategy, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Get weights for a pruning strategy with optional overrides.

    Args:
        strategy: PruningStrategy enum value
        overrides: Optional dict of weight overrides

    Returns:
        Dictionary of strategy weights
    """
    weights = STRATEGY_WEIGHTS[strategy].copy()

    if overrides:
        weights.update(overrides)

    return weights


def register_strategy(benchmark_name: str, strategy: PruningStrategy) -> None:
    """Register a new benchmark's default strategy.

    Args:
        benchmark_name: Name of the benchmark
        strategy: Default pruning strategy to use
    """
    DEFAULT_STRATEGIES[benchmark_name] = strategy
