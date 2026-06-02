# Copyright (c) Alibaba, Inc. and its affiliates.
"""
Cognitive Heuristics for Reasoning Benchmarks (AA-LCR)

Implements validated percentile-based heuristics for computing 12 cognitive
dimension scores for reasoning samples. Based on Scales++ methodology.

Dimensions:
1. Multi-Hop Reasoning
2. Context Length Complexity
3. Document Synthesis
4. Domain Knowledge (Legal)
5. Domain Knowledge (Financial)
6. Domain Knowledge (Technical)
7. Information Extraction
8. Comparative Analysis
9. List Generation
10. Quantitative Reasoning
11. Temporal Reasoning
12. Inference Complexity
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


def count_transition_words(text: str) -> int:
    """
    Count transition words indicating reasoning steps.

    Transition words signal logical progression in reasoning traces.
    """
    transitions = [
        'also',
        'then',
        'next',
        'first',
        'second',
        'third',
        'thus',
        'therefore',
        'so',
        'but',
        'however',
        'additionally',
        'moreover',
        'furthermore',
        'now',
        'check',
        'look',
        'verify',
        'also maybe',
        'any other',
    ]
    text_lower = text.lower()
    count = sum(text_lower.count(word) for word in transitions)
    return count


def percentile_score(value: float, all_values: list[float], reverse: bool = False) -> int:
    """
    Convert a continuous value to 1-5 score via percentile binning.

    Args:
        value: The value to score
        all_values: All values in the distribution (for percentile calculation)
        reverse: If True, lower values get higher scores (e.g., for easiness)

    Returns:
        Score from 1 (low/easy) to 5 (high/hard)
    """
    if len(all_values) == 1:
        return 3  # Middle score if only one value

    # Calculate percentile
    percentile = stats.percentileofscore(all_values, value, kind='rank')

    if reverse:
        percentile = 100 - percentile

    # Bin into 1-5 scale
    if percentile <= 20:
        return 1
    elif percentile <= 40:
        return 2
    elif percentile <= 60:
        return 3
    elif percentile <= 80:
        return 4
    else:
        return 5


# ============================================================================
# Raw Feature Extraction
# ============================================================================


def extract_raw_features(sample: dict[str, Any]) -> dict[str, Any]:
    """
    Extract raw measurable features from AA-LCR sample (no scoring yet).

    This is Pass 1 of the two-pass approach. Extract all observable features
    before computing percentile-based scores.

    Args:
        sample: AA-LCR prediction sample with metadata and model_output

    Returns:
        Dictionary of raw features (continuous values, boolean flags, counts)
    """
    question = sample['metadata']['question']
    question_lower = question.lower()
    input_tokens = sample['metadata']['input_tokens']
    urls = sample['metadata']['data_source_urls']
    doc_count = len(urls.split(';'))

    reasoning = sample['model_output']['choices'][0]['message']['content'][0]['reasoning']
    answer = sample['model_output']['choices'][0]['message']['content'][1]['text']

    # Count reasoning steps and lengths
    reasoning_steps = count_transition_words(reasoning)
    reasoning_len = len(reasoning)
    answer_len = len(answer)
    question_len = len(question)

    # Boolean flags (keyword-based)
    has_conditional = any(
        kw in question_lower for kw in ['if', 'assuming', 'suppose', 'given that', 'provided that']
    )

    has_synthesis = any(
        kw in question_lower for kw in ['across', 'throughout', 'all documents', 'compare', 'between']
    )

    has_quantitative = any(
        kw in question_lower
        for kw in ['calculate', 'compute', 'percent', 'percentage', 'how many', 'number of']
    )

    has_temporal = any(
        kw in question_lower for kw in ['quarter', 'fy', 'q1', 'q2', 'q3', 'q4', 'year', 'before', 'after']
    )

    has_list = any(kw in question_lower for kw in ['list all', 'list the', 'enumerate', 'identify all'])

    # Domain keyword counts
    legal_keywords = [
        'regulation',
        'act',
        'section',
        'clause',
        'legislation',
        'compliance',
        'legal',
        'law',
        'statute',
    ]
    financial_keywords = [
        'revenue',
        'margin',
        'operating margin',
        'earnings',
        'profit',
        'fy',
        'fiscal year',
        'guidance',
        'ebitda',
    ]
    technical_keywords = [
        'algorithm',
        'protocol',
        'framework',
        'architecture',
        'implementation',
        'system',
        'infrastructure',
    ]

    legal_count = sum(kw in question_lower for kw in legal_keywords)
    financial_count = sum(kw in question_lower for kw in financial_keywords)
    technical_count = sum(kw in question_lower for kw in technical_keywords)

    # Comparison signals
    comparison_keywords = ['compare', 'contrast', 'difference', 'versus', 'vs', 'between']
    comparison_signals = sum(kw in question_lower for kw in comparison_keywords)

    return {
        'input_tokens': input_tokens,
        'doc_count': doc_count,
        'reasoning_steps': reasoning_steps,
        'reasoning_len': reasoning_len,
        'answer_len': answer_len,
        'question_len': question_len,
        'has_conditional': has_conditional,
        'has_synthesis': has_synthesis,
        'has_quantitative': has_quantitative,
        'has_temporal': has_temporal,
        'has_list': has_list,
        'legal_count': legal_count,
        'financial_count': financial_count,
        'technical_count': technical_count,
        'comparison_signals': comparison_signals,
    }


def compute_cognitive_score(
    raw_features: dict[str, Any], all_raw_features: list[dict[str, Any]]
) -> dict[str, int]:
    """
    Compute cognitive dimension scores (1-5 scale) using percentile-based scoring.

    This is Pass 2 of the two-pass approach. Compute scores from raw features
    using global percentiles for continuous values and keyword-based thresholds
    for categorical features.

    Args:
        raw_features: Raw features for a single sample
        all_raw_features: Raw features for all samples (for percentile calculation)

    Returns:
        Dictionary mapping dimension names to scores (1-5)
    """
    # Extract distributions for percentile scoring
    all_input_tokens = [f['input_tokens'] for f in all_raw_features]
    all_doc_counts = [f['doc_count'] for f in all_raw_features]
    all_reasoning_steps = [f['reasoning_steps'] for f in all_raw_features]
    all_reasoning_lens = [f['reasoning_len'] for f in all_raw_features]

    scores = {}

    # 1. Multi-Hop Reasoning - Combine step count AND reasoning length
    step_score = percentile_score(raw_features['reasoning_steps'], all_reasoning_steps)
    len_score = percentile_score(raw_features['reasoning_len'], all_reasoning_lens)
    scores['multi_hop_reasoning'] = round((step_score + len_score) / 2)

    # 2. Context Length Complexity
    scores['context_length_complexity'] = percentile_score(raw_features['input_tokens'], all_input_tokens)

    # 3. Document Synthesis
    base_synthesis = percentile_score(raw_features['doc_count'], all_doc_counts)
    synthesis_boost = 1 if raw_features['has_synthesis'] else 0
    scores['document_synthesis'] = min(5, base_synthesis + synthesis_boost)

    # 4. Domain (Legal)
    scores['domain_legal'] = min(5, 1 + raw_features['legal_count'])

    # 5. Domain (Financial) - Boosted scoring
    if raw_features['financial_count'] >= 2:
        scores['domain_financial'] = 5
    elif raw_features['financial_count'] == 1:
        scores['domain_financial'] = 3
    else:
        scores['domain_financial'] = 1

    # 6. Domain (Technical)
    if raw_features['technical_count'] >= 2:
        scores['domain_technical'] = 5
    elif raw_features['technical_count'] == 1:
        scores['domain_technical'] = 3
    else:
        scores['domain_technical'] = 1

    # 7. Information Extraction - Inverse of doc_count
    scores['information_extraction'] = percentile_score(raw_features['doc_count'], all_doc_counts, reverse=True)

    # 8. Comparative Analysis - Multi-signal gradation
    comparison_signals = raw_features['comparison_signals']
    if comparison_signals >= 3:
        scores['comparative_analysis'] = 5
    elif comparison_signals == 2:
        scores['comparative_analysis'] = 4
    elif comparison_signals == 1:
        scores['comparative_analysis'] = 3
    else:
        scores['comparative_analysis'] = 1

    # 9. List Generation
    scores['list_generation'] = 5 if raw_features['has_list'] else 1

    # 10. Quantitative Reasoning
    scores['quantitative_reasoning'] = 5 if raw_features['has_quantitative'] else 1

    # 11. Temporal Reasoning
    scores['temporal_reasoning'] = 4 if raw_features['has_temporal'] else 1

    # 12. Inference - Reasoning length + conditional boost
    base_inference = percentile_score(raw_features['reasoning_len'], all_reasoning_lens)
    inference_boost = 1 if raw_features['has_conditional'] else 0
    scores['inference'] = min(5, base_inference + inference_boost)

    return scores


# ============================================================================
# Cognitive Heuristic Implementation
# ============================================================================


class ReasoningCognitiveHeuristic:
    """
    Cognitive heuristic for reasoning benchmarks (AA-LCR).

    Implements the CognitiveHeuristic protocol to extract 12-dimensional
    cognitive features from reasoning samples without calling LLMs.
    """

    dimension_names = [
        'multi_hop_reasoning',
        'context_length_complexity',
        'document_synthesis',
        'domain_legal',
        'domain_financial',
        'domain_technical',
        'information_extraction',
        'comparative_analysis',
        'list_generation',
        'quantitative_reasoning',
        'temporal_reasoning',
        'inference',
    ]

    def extract_raw_features(self, sample: dict[str, Any]) -> dict[str, Any]:
        """Extract raw features from a reasoning sample."""
        return extract_raw_features(sample)

    def compute_scores(self, samples: list[dict[str, Any]]) -> np.ndarray:
        """
        Compute cognitive dimension scores for all samples.

        Args:
            samples: List of AA-LCR samples with metadata and model_output

        Returns:
            Numpy array of shape (n_samples, 12) with scores in [1, 5]
        """
        logger.info(f"Computing cognitive scores for {len(samples)} reasoning samples...")

        # Pass 1: Extract raw features for all samples
        all_raw_features = [self.extract_raw_features(sample) for sample in samples]

        # Pass 2: Compute percentile-based scores
        cognitive_scores = []
        for i, raw_features in enumerate(all_raw_features):
            scores = compute_cognitive_score(raw_features, all_raw_features)
            # Convert to ordered list matching dimension_names
            score_vector = [scores[dim] for dim in self.dimension_names]
            cognitive_scores.append(score_vector)

            if (i + 1) % 10 == 0:
                logger.info(f"  Processed {i + 1}/{len(samples)} samples")

        cognitive_matrix = np.array(cognitive_scores, dtype=np.float32)

        logger.info(f"✓ Cognitive matrix computed: shape={cognitive_matrix.shape}")
        logger.info("Dimension score ranges:")
        for i, dim in enumerate(self.dimension_names):
            col = cognitive_matrix[:, i]
            logger.info(f"  {dim:30s}: min={col.min():.0f}, mean={col.mean():.2f}, max={col.max():.0f}")

        return cognitive_matrix
