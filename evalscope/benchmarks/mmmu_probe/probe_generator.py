# Copyright (c) Alibaba, Inc. and its affiliates.
"""Build probe-variant prompts/manifest rows for selected MMMU samples."""

from __future__ import annotations

import copy
import re
from typing import Any

from .config import ProbeConfig
from .data_loader import IMAGE_DATA_URI_RE, iter_base64_images
from .image_transforms import apply_transform

OCR_SUFFIX = (
    'First transcribe all visible text in the image, then answer the original question.\n\n'
    '{question}'
)
SPATIAL_SUFFIX = (
    'Answer the original question, then specify the spatial location or count requested '
    'by the image (position/quadrant/count).\n\n{question}'
)

PROBE_TYPE_TO_TRANSFORM = {
    'degraded_blur': 'blur',
    'degraded_rotate': 'rotate',
    'degraded_jpeg': 'jpeg',
}


def _replace_first_image(messages: list[dict[str, Any]], new_b64: str) -> list[dict[str, Any]]:
    updated = copy.deepcopy(messages)
    replaced = False
    for message in updated:
        content = message.get('content')
        if isinstance(content, str) and not replaced:
            if IMAGE_DATA_URI_RE.search(content):
                message['content'] = IMAGE_DATA_URI_RE.sub(
                    f'![image](data:image/png;base64,{new_b64})',
                    content,
                    count=1,
                )
                replaced = True
        elif isinstance(content, list):
            for part in content:
                if part.get('type') == 'image_url' and not replaced:
                    part['image_url']['url'] = f'data:image/png;base64,{new_b64}'
                    replaced = True
                    break
    return updated


def _rewrite_question_in_messages(messages: list[dict[str, Any]], new_question: str) -> list[dict[str, Any]]:
    updated = copy.deepcopy(messages)
    for message in updated:
        content = message.get('content')
        if isinstance(content, str):
            # Replace text before first image marker if present, else prepend instruction.
            if '<image' in content:
                prefix, _, suffix = content.partition('<image')
                message['content'] = new_question + '\n\n<image' + suffix
            else:
                message['content'] = new_question
    return updated


def generate_probe_variants(
    sample: dict[str, Any],
    config: ProbeConfig,
) -> list[dict[str, Any]]:
    """Return manifest rows, one per enabled probe type."""
    messages = sample.get('messages') or []
    images = list(iter_base64_images(messages))
    if not images:
        return []

    base_image = images[0]
    question = sample.get('question_text', '')
    variants: list[dict[str, Any]] = []

    for probe_type in config.probe_types:
        variant_messages = copy.deepcopy(messages)
        if probe_type == 'baseline':
            pass
        elif probe_type == 'ocr_stress':
            variant_messages = _rewrite_question_in_messages(
                variant_messages,
                OCR_SUFFIX.format(question=question),
            )
        elif probe_type == 'spatial_precision':
            variant_messages = _rewrite_question_in_messages(
                variant_messages,
                SPATIAL_SUFFIX.format(question=question),
            )
        elif probe_type in PROBE_TYPE_TO_TRANSFORM:
            transform = PROBE_TYPE_TO_TRANSFORM[probe_type]
            new_b64 = apply_transform(
                base_image,
                transform,  # type: ignore[arg-type]
                blur_sigma=config.blur_sigma,
                rotation_degrees=config.rotation_degrees,
                jpeg_quality=config.jpeg_quality,
            )
            variant_messages = _replace_first_image(variant_messages, new_b64)
        else:
            continue

        variants.append(
            {
                'global_index': sample['global_index'],
                'subject': sample.get('subject'),
                'stress_axis': sample.get('stress_axis'),
                'probe_type': probe_type,
                'target': sample.get('target'),
                'messages': variant_messages,
            }
        )

    return variants
