# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Benchmark Pruning Modules

This package provides hybrid cognitive pruning for benchmark compression,
combining Scales++ cognitive heuristics with IRT-based discrimination analysis.

Two modes are supported:
1. Fast path (default): Load pre-computed pruned indices (instant)
2. Recompute mode (optional): Run full pipeline with configurable parameters (2-3 min)
"""

import importlib.util
from typing import NoReturn

from .index_loader import load_pruned_indices, load_pruning_metadata

__all__ = [
    'load_pruned_indices',
    'load_pruning_metadata',
    'require_pruning_deps',
]


def require_pruning_deps() -> None | NoReturn:
    """
    Check if optional pruning dependencies are installed.

    Raises:
        ImportError: If umap-learn, scikit-learn, or scipy are not installed,
                     with instructions on how to install them.
    """
    missing = []

    if not importlib.util.find_spec('umap'):
        missing.append('umap-learn')
    if not importlib.util.find_spec('sklearn'):
        missing.append('scikit-learn')
    if not importlib.util.find_spec('scipy'):
        missing.append('scipy')

    if missing:
        raise ImportError(
            f"Pruning dependencies not installed: {', '.join(missing)}\n\n"
            "The recompute mode requires additional dependencies for UMAP clustering and IRT analysis.\n"
            "Install them with:\n\n"
            "    pip install -e '.[pruning]'\n\n"
            "Or install individually:\n\n"
            f"    pip install {' '.join(missing)}\n\n"
            "Note: The default fast path (pre-computed indices) does not require these dependencies."
        )


# Lazy imports for heavy dependencies (only loaded when needed)
def _get_pipeline():
    """Lazy import of HybridCognitivePruner to avoid loading heavy deps."""
    require_pruning_deps()
    from .pipeline import HybridCognitivePruner
    return HybridCognitivePruner


# Export lazy-loaded symbols
__all__.append('HybridCognitivePruner')

def __getattr__(name):
    """Support lazy loading of heavy modules."""
    if name == 'HybridCognitivePruner':
        return _get_pipeline()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
