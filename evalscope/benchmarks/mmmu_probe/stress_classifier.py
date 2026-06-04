# Copyright (c) Alibaba, Inc. and its affiliates.
"""Rule-based encoder-stress axis classification for MMMU samples."""

from __future__ import annotations

import re
from typing import Any

STRESS_AXES = (
    'document_ocr',
    'spatial',
    'fine_grained',
    'geometric',
    'compression',
)

IMG_TYPE_RULES: dict[str, str] = {
    'table': 'document_ocr',
    'chart': 'document_ocr',
    'notation': 'document_ocr',
    'screenshot': 'document_ocr',
    'scan': 'document_ocr',
    'diagram': 'spatial',
    'map': 'spatial',
    'plot': 'spatial',
    'graph': 'spatial',
    'tree': 'spatial',
    'blueprint': 'spatial',
    'sketch': 'spatial',
    'microscop': 'fine_grained',
    'medical': 'fine_grained',
    'pathological': 'fine_grained',
    'chemical': 'fine_grained',
    'structure': 'fine_grained',
    'body scan': 'fine_grained',
    'x-ray': 'fine_grained',
    'geometric': 'geometric',
    'shape': 'geometric',
    'photograph': 'compression',
    'painting': 'compression',
    'portrait': 'compression',
    'landscape': 'compression',
    'comic': 'compression',
    'poster': 'compression',
    'logo': 'compression',
    'sculpture': 'compression',
}

QUESTION_RULES: list[tuple[str, str]] = [
    (r'\b(read|transcribe|label|text in|written|table|chart|graph|axis|legend)\b', 'document_ocr'),
    (r'\b(where|position|quadrant|adjacent|left|right|above|below|between|layout|diagram)\b', 'spatial'),
    (r'\b(identify|which structure|recogni[sz]e|symbol|cell|organ|component)\b', 'fine_grained'),
    (r'\b(angle|rotate|orientation|triangle|circle|geometry|degree)\b', 'geometric'),
    (r'\b(detail|resolution|texture|pixel|blur|compress)\b', 'compression'),
]


def classify_stress_axis(sample: dict[str, Any]) -> str:
    """Return primary encoder-stress axis for a sample."""
    scores = score_stress_axes(sample)
    return max(scores, key=scores.get)


def score_stress_axes(sample: dict[str, Any]) -> dict[str, float]:
    """Return unnormalized stress-axis scores (higher = stronger match)."""
    scores = {axis: 0.0 for axis in STRESS_AXES}
    img_type = str(sample.get('img_type', '')).lower()
    question = str(sample.get('question_text', '')).lower()

    for token, axis in IMG_TYPE_RULES.items():
        if token in img_type:
            scores[axis] += 2.0

    for pattern, axis in QUESTION_RULES:
        if re.search(pattern, question, flags=re.IGNORECASE):
            scores[axis] += 1.0

    if '<image' in question:
        scores['spatial'] += 0.5

    if sample.get('question_type') == 'open':
        scores['document_ocr'] += 0.25

    # Default bucket when nothing matches
    if max(scores.values()) <= 0:
        scores['document_ocr'] += 1.0

    return scores


def classify_batch(samples: list[dict[str, Any]]) -> list[str]:
    return [classify_stress_axis(s) for s in samples]
