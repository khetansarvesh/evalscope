# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Universal Pruned Benchmark Adapter Package

Provides generic pruning capability for any evalscope benchmark.

Usage:
    evalscope eval --datasets pruned \\
        --dataset-args '{"base_dataset": "live_code_bench", "target_size": 100}'
"""

from .config import PruningConfig
from .strategy_registry import PruningStrategy, detect_strategy, get_strategy_weights, register_strategy
from .universal_pruned_adapter import UniversalPrunedAdapter

__all__ = [
    'UniversalPrunedAdapter',
    'PruningConfig',
    'PruningStrategy',
    'detect_strategy',
    'get_strategy_weights',
    'register_strategy',
]
