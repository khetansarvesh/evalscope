# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Cognitive Heuristics for Coding Benchmarks (LiveCodeBench)

Implements percentile-based heuristics for computing 12 cognitive
dimension scores for coding problems. Based on Scales++ methodology.

Dimensions:
1. Algorithm Knowledge
2. Data Structure Complexity
3. Multi-Step Solution Complexity
4. Optimization Requirement
5. Specification Complexity
6. Edge Case Coverage
7. I/O Parsing Complexity
8. Mathematical Reasoning
9. String Manipulation
10. Graph/Tree Domain
11. Implementation Length
12. Recursion/State Management
"""

import re
from typing import Any

import numpy as np
from scipy import stats

from evalscope.utils.logger import get_logger

from .base import CognitiveHeuristic, CognitiveMatrix

logger = get_logger()


# ============================================================================
# Helper Functions
# ============================================================================


def extract_code_from_solution(solution_text: str) -> str:
    """Extract Python code from markdown solution text."""
    # Look for ```python code blocks
    code_blocks = re.findall(r'```python\n(.*?)\n```', solution_text, re.DOTALL)
    if code_blocks:
        return '\n'.join(code_blocks)

    # Fallback: treat entire text as code if no markdown
    return solution_text


def count_lines_of_code(code: str) -> int:
    """Count non-empty, non-comment lines of code."""
    lines = [line.strip() for line in code.split('\n')]
    loc = sum(1 for line in lines if line and not line.startswith('#'))
    return loc


def percentile_score(value: float, all_values: list[float], reverse: bool = False) -> int:
    """
    Convert value to 1-5 score based on percentile in dataset.

    Args:
        value: The value to score
        all_values: All values from dataset
        reverse: If True, lower percentiles get higher scores

    Returns:
        Score from 1-5
    """
    if len(all_values) == 1:
        return 3

    percentile = stats.percentileofscore(all_values, value)

    if reverse:
        percentile = 100 - percentile

    if percentile >= 80:
        return 5
    elif percentile >= 60:
        return 4
    elif percentile >= 40:
        return 3
    elif percentile >= 20:
        return 2
    else:
        return 1


# ============================================================================
# Raw Feature Extraction
# ============================================================================


def extract_raw_features_coding(sample: dict[str, Any]) -> dict[str, Any]:
    """
    Extract raw features from LiveCodeBench sample.

    Args:
        sample: LiveCodeBench prediction sample

    Returns:
        Dictionary of raw features
    """
    try:
        reasoning = sample['model_output']['choices'][0]['message']['content'][0]['reasoning']
        solution_text = sample['model_output']['choices'][0]['message']['content'][1]['text']
    except (KeyError, IndexError):
        reasoning = ""
        solution_text = ""

    solution_code = extract_code_from_solution(solution_text)

    # Basic measurements
    reasoning_length = len(reasoning)
    reasoning_word_count = len(reasoning.split())
    solution_loc = count_lines_of_code(solution_code)

    text_lower = (reasoning + " " + solution_text).lower()
    code_lower = solution_code.lower()

    # ========================================================================
    # Dimension 1: Algorithm Knowledge
    # ========================================================================
    algorithm_keywords = {
        # Advanced (5)
        'segment_tree': ['segment tree', 'segtree'],
        'fenwick': ['fenwick', 'bit'],
        'suffix': ['suffix array', 'suffix tree'],
        'kmp': ['kmp', 'knuth-morris'],
        'dp_advanced': ['longest common subsequence', 'longest increasing', 'knapsack'],
        # Intermediate (4)
        'dp': ['dynamic programming', 'memoization', 'tabulation'],
        'dijkstra': ['dijkstra', 'shortest path'],
        'binary_search': ['binary search', 'bisect'],
        'dfs_bfs': ['depth first', 'breadth first', 'dfs', 'bfs'],
        'topological': ['topological', 'topsort'],
        # Basic (3)
        'greedy': ['greedy'],
        'two_pointers': ['two pointer'],
        'sliding_window': ['sliding window'],
        'divide_conquer': ['divide and conquer', 'merge sort'],
    }

    detected_algorithms = []
    max_algo_complexity = 1  # Default: no specific algorithm

    for algo, keywords in algorithm_keywords.items():
        if any(kw in text_lower for kw in keywords):
            detected_algorithms.append(algo)
            if algo in ['segment_tree', 'fenwick', 'suffix', 'kmp', 'dp_advanced']:
                max_algo_complexity = max(max_algo_complexity, 5)
            elif algo in ['dp', 'dijkstra', 'binary_search', 'dfs_bfs', 'topological']:
                max_algo_complexity = max(max_algo_complexity, 4)
            elif algo in ['greedy', 'two_pointers', 'sliding_window', 'divide_conquer']:
                max_algo_complexity = max(max_algo_complexity, 3)

    # ========================================================================
    # Dimension 2: Data Structure Complexity
    # ========================================================================
    ds_complexity_map = {
        # Very Advanced (5)
        'segment': 5,
        'fenwick': 5,
        'disjoint': 5,
        'union-find': 5,
        # Advanced (4)
        'tree': 4,
        'graph': 4,
        'trie': 4,
        # Intermediate (3)
        'stack': 3,
        'queue': 3,
        'deque': 3,
        'heap': 3,
        'priority': 3,
        'heapq': 3,
        # Basic (2)
        'hash': 2,
        'dict': 2,
        'set': 2,
        'defaultdict': 2,
        'counter': 2,
        'hashmap': 2,
        'hashset': 2,
    }

    max_ds_complexity = 1  # Default: array/list
    detected_structures = []

    for ds, complexity in ds_complexity_map.items():
        if ds in text_lower:
            detected_structures.append(ds)
            max_ds_complexity = max(max_ds_complexity, complexity)

    # ========================================================================
    # Dimension 3: Multi-Step Solution Complexity
    # ========================================================================
    function_count = solution_code.count('def ')

    transition_words = [
        'first',
        'then',
        'next',
        'after',
        'finally',
        'step',
        'phase',
        'now',
        'observation',
        'compute',
        'calculate',
    ]
    reasoning_steps = sum(reasoning.lower().count(word) for word in transition_words)

    combined_complexity = 0.5 * solution_loc + 15 * function_count + 8 * reasoning_steps

    # ========================================================================
    # Dimension 4: Optimization Requirement
    # ========================================================================
    optimization_keywords = [
        'optimize',
        'efficient',
        'complexity',
        'o(n)',
        'o(log n)',
        'time limit',
        'tle',
        'too slow',
        'brute force',
    ]

    optimization_mentions = sum(1 for kw in optimization_keywords if kw in text_lower)

    # Extract constraint numbers (e.g., "N up to 2e5")
    constraints = re.findall(r'(?:n|m)\s*(?:up to|<=|≤)\s*(\d+(?:e\d+)?)', text_lower)

    max_constraint = 0
    for c in constraints:
        try:
            if 'e' in c:
                max_constraint = max(max_constraint, float(c))
            else:
                max_constraint = max(max_constraint, int(c))
        except Exception:
            pass

    # ========================================================================
    # Dimension 5: Specification Complexity (reasoning length as proxy)
    # ========================================================================
    # (uses reasoning_length)

    # ========================================================================
    # Dimension 6: Edge Case Coverage
    # ========================================================================
    edge_keywords = [
        'empty',
        'null',
        'zero',
        'negative',
        'overflow',
        'duplicate',
        'single',
        'base case',
        'corner case',
        'edge case',
        'special case',
        'boundary',
    ]

    edge_mentions = sum(1 for kw in edge_keywords if kw in text_lower)

    if_count = solution_code.count('if ')
    edge_complexity = edge_mentions + 0.2 * if_count

    # ========================================================================
    # Dimension 7: I/O Parsing Complexity
    # ========================================================================
    has_stdin_read = 'sys.stdin.read' in code_lower or 'input()' in code_lower
    has_parsing = any(kw in code_lower for kw in ['split', 'map(', 'int(', 'float('])
    has_formatted_output = any(kw in code_lower for kw in ['format', 'f"', '.join('])

    io_mentions = text_lower.count('input') + text_lower.count('output') + text_lower.count('parse')

    io_score = 1
    if has_stdin_read:
        io_score += 1
    if has_parsing:
        io_score += 1
    if has_formatted_output:
        io_score += 1
    if io_mentions > 2:
        io_score += 1

    # ========================================================================
    # Dimension 8: Mathematical Reasoning
    # ========================================================================
    math_keywords_complex = {
        # Very Advanced (5)
        'chinese remainder': 5,
        'game theory': 5,
        'matrix': 5,
        # Advanced (4)
        'probability': 4,
        'expected value': 4,
        'number theory': 4,
        'fermat': 4,
        'modular exponentiation': 4,
        'binomial': 4,
        # Intermediate (3)
        'factorial': 3,
        'permutation': 3,
        'combination': 3,
        'combinatorics': 3,
        'euclidean': 3,
        'sieve': 3,
        'logarithm': 3,
        'exponent': 3,
        # Basic (2-3)
        'prime': 3,
        'gcd': 3,
        'lcm': 2,
        'modulo': 3,
        'mod': 3,
        'divisor': 2,
        'multiple': 2,
        'arithmetic': 2,
        'geometric': 3,
        'sum': 2,
        'product': 2,
        'quotient': 2,
        'remainder': 2,
    }

    max_math_complexity = 1
    detected_math = []

    for concept, complexity in math_keywords_complex.items():
        if concept in text_lower:
            detected_math.append(concept)
            max_math_complexity = max(max_math_complexity, complexity)

    # Boost if multiple math concepts detected
    if len(detected_math) >= 3:
        max_math_complexity = min(5, max_math_complexity + 1)

    # ========================================================================
    # Dimension 9: String Manipulation
    # ========================================================================
    string_keywords = ['substring', 'palindrome', 'anagram', 'pattern', 'prefix', 'suffix', 'lexicographic', 'character']

    string_mentions = sum(1 for kw in string_keywords if kw in text_lower)

    string_methods = ['replace', 'find', 'strip', 'split', 'join', 'startswith', 'endswith']
    has_string_methods = sum(1 for method in string_methods if method in code_lower)

    string_intensity = string_mentions + has_string_methods

    # ========================================================================
    # Dimension 10: Graph/Tree Domain
    # ========================================================================
    graph_keywords = [
        'graph',
        'tree',
        'node',
        'edge',
        'vertex',
        'path',
        'cycle',
        'connected',
        'component',
        'root',
        'leaf',
        'parent',
        'child',
    ]

    graph_mentions = sum(1 for kw in graph_keywords if kw in text_lower)

    # ========================================================================
    # Dimension 11: Implementation Length (LOC)
    # ========================================================================
    # (uses solution_loc)

    # ========================================================================
    # Dimension 12: Recursion/State Management
    # ========================================================================
    has_explicit_recursion = any(kw in text_lower for kw in ['recursive', 'recursion', 'backtrack'])
    has_memoization = any(kw in text_lower for kw in ['memoization', '@cache', '@lru_cache', 'dp'])

    recursion_score = 1
    if has_explicit_recursion:
        recursion_score += 1
    if has_memoization:
        recursion_score += 2  # DP with memoization is more complex

    # ========================================================================
    # Return all raw features
    # ========================================================================
    return {
        'index': sample.get('index', 0),
        # Dimension 1: Algorithm Knowledge
        'algorithms': detected_algorithms,
        'algorithm_complexity': max_algo_complexity,
        # Dimension 2: Data Structure Complexity
        'data_structures': detected_structures,
        'ds_complexity': max_ds_complexity,
        # Dimension 3: Multi-Step Solution
        'solution_loc': solution_loc,
        'function_count': function_count,
        'reasoning_steps': reasoning_steps,
        'combined_complexity': combined_complexity,
        # Dimension 4: Optimization Requirement
        'optimization_mentions': optimization_mentions,
        'max_constraint': max_constraint,
        # Dimension 5: Specification Complexity
        'reasoning_length': reasoning_length,
        'reasoning_word_count': reasoning_word_count,
        # Dimension 6: Edge Case Coverage
        'edge_mentions': edge_mentions,
        'if_count': if_count,
        'edge_complexity': edge_complexity,
        # Dimension 7: I/O Parsing
        'io_score': io_score,
        # Dimension 8: Mathematical Reasoning
        'math_concepts': detected_math,
        'math_complexity': max_math_complexity,
        # Dimension 9: String Manipulation
        'string_intensity': string_intensity,
        # Dimension 10: Graph/Tree Domain
        'graph_mentions': graph_mentions,
        # Dimension 11: Implementation Length
        # (uses solution_loc)
        # Dimension 12: Recursion/State
        'recursion_score': recursion_score,
    }


def compute_cognitive_scores_coding(
    raw_features: dict[str, Any], all_raw_features: list[dict[str, Any]]
) -> dict[str, int]:
    """
    Compute 12 cognitive dimension scores using percentile-based heuristics.

    Args:
        raw_features: Raw features for single sample
        all_raw_features: Raw features for all samples

    Returns:
        Dictionary with 12 cognitive dimension scores (1-5)
    """
    scores = {}

    # 1. Algorithm Knowledge
    scores['algorithm_knowledge'] = raw_features['algorithm_complexity']

    # 2. Data Structure Complexity
    scores['data_structure_complexity'] = raw_features['ds_complexity']

    # 3. Multi-Step Solution Complexity
    all_combined = [f['combined_complexity'] for f in all_raw_features]
    scores['multi_step_solution'] = percentile_score(raw_features['combined_complexity'], all_combined)

    # 4. Optimization Requirement
    constraint = raw_features['max_constraint']
    opt_mentions = raw_features['optimization_mentions']

    # Require BOTH constraints and mentions for high scores
    if constraint > 1e5 and opt_mentions >= 2:
        scores['optimization_requirement'] = 5
    elif constraint > 1e5 or (constraint > 1e4 and opt_mentions >= 1):
        scores['optimization_requirement'] = 4
    elif constraint > 1e4 or opt_mentions >= 1:
        scores['optimization_requirement'] = 3
    elif constraint > 100:
        scores['optimization_requirement'] = 2
    else:
        scores['optimization_requirement'] = 1

    # 5. Specification Complexity
    all_reasoning_lengths = [f['reasoning_length'] for f in all_raw_features]
    scores['specification_complexity'] = percentile_score(raw_features['reasoning_length'], all_reasoning_lengths)

    # 6. Edge Case Coverage
    all_edge_complexity = [f['edge_complexity'] for f in all_raw_features]
    scores['edge_case_coverage'] = percentile_score(raw_features['edge_complexity'], all_edge_complexity)

    # 7. I/O Parsing Complexity (LiveCodeBench has mostly simple I/O, cap at 2)
    io_score = raw_features['io_score']
    if io_score >= 4:
        scores['io_parsing_complexity'] = 2
    else:
        scores['io_parsing_complexity'] = 1

    # 8. Mathematical Reasoning
    scores['mathematical_reasoning'] = raw_features['math_complexity']

    # 9. String Manipulation
    intensity = raw_features['string_intensity']
    if intensity == 0:
        scores['string_manipulation'] = 1
    elif intensity <= 3:
        scores['string_manipulation'] = 2
    elif intensity <= 6:
        scores['string_manipulation'] = 3
    elif intensity <= 9:
        scores['string_manipulation'] = 4
    else:
        scores['string_manipulation'] = 5

    # 10. Graph/Tree Domain
    graph_intensity = raw_features['graph_mentions']
    if graph_intensity == 0:
        scores['graph_tree_domain'] = 1
    elif graph_intensity <= 2:
        scores['graph_tree_domain'] = 2
    elif graph_intensity <= 4:
        scores['graph_tree_domain'] = 3
    elif graph_intensity <= 7:
        scores['graph_tree_domain'] = 4
    else:
        scores['graph_tree_domain'] = 5

    # 11. Implementation Length
    all_locs = [f['solution_loc'] for f in all_raw_features]
    scores['implementation_length'] = percentile_score(raw_features['solution_loc'], all_locs)

    # 12. Recursion/State Management
    scores['recursion_state_management'] = min(5, raw_features['recursion_score'])

    return scores


# ============================================================================
# Cognitive Heuristic Implementation
# ============================================================================


class CodingCognitiveHeuristic:
    """
    Cognitive heuristic for coding benchmarks (LiveCodeBench).

    Implements the CognitiveHeuristic protocol to extract 12-dimensional
    cognitive features from coding samples without calling LLMs.
    """

    dimension_names = [
        'algorithm_knowledge',
        'data_structure_complexity',
        'multi_step_solution',
        'optimization_requirement',
        'specification_complexity',
        'edge_case_coverage',
        'io_parsing_complexity',
        'mathematical_reasoning',
        'string_manipulation',
        'graph_tree_domain',
        'implementation_length',
        'recursion_state_management',
    ]

    def extract_raw_features(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Extract raw features from a coding sample."""
        return extract_raw_features_coding(sample)

    def compute_scores(self, samples: list[dict[str, Any]]) -> np.ndarray:
        """
        Compute cognitive dimension scores for all samples.

        Args:
            samples: List of LiveCodeBench samples with metadata and model_output

        Returns:
            Numpy array of shape (n_samples, 12) with scores in [1, 5]
        """
        logger.info(f"Computing cognitive scores for {len(samples)} coding samples...")

        # Pass 1: Extract raw features for all samples
        all_raw_features = [self.extract_raw_features(sample) for sample in samples]

        # Pass 2: Compute percentile-based scores
        cognitive_scores = []
        for i, raw_features in enumerate(all_raw_features):
            scores = compute_cognitive_scores_coding(raw_features, all_raw_features)
            # Convert to ordered list matching dimension_names
            score_vector = [scores[dim] for dim in self.dimension_names]
            cognitive_scores.append(score_vector)

            if (i + 1) % 25 == 0:
                logger.info(f"  Processed {i + 1}/{len(samples)} samples")

        cognitive_matrix = np.array(cognitive_scores, dtype=np.float32)

        logger.info(f"✓ Cognitive matrix computed: shape={cognitive_matrix.shape}")
        logger.info("Dimension score ranges:")
        for i, dim in enumerate(self.dimension_names):
            col = cognitive_matrix[:, i]
            logger.info(f"  {dim:30s}: min={col.min():.0f}, mean={col.mean():.2f}, max={col.max():.0f}")

        return cognitive_matrix
