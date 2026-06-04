# Copyright (c) Alibaba, Inc. and its affiliates.
"""Deterministic image degradation transforms for encoder-stress probes."""

from __future__ import annotations

import base64
import io
from typing import Literal

from PIL import Image, ImageFilter

TransformName = Literal['blur', 'rotate', 'jpeg']


def _decode_image(image_b64: str) -> Image.Image:
    raw = base64.b64decode(image_b64)
    return Image.open(io.BytesIO(raw)).convert('RGB')


def _encode_image(image: Image.Image, *, fmt: str = 'PNG', quality: int = 95) -> str:
    buf = io.BytesIO()
    if fmt.upper() == 'JPEG':
        image.save(buf, format='JPEG', quality=quality)
    else:
        image.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('ascii')


def apply_transform(
    image_b64: str,
    transform: TransformName,
    *,
    blur_sigma: float = 2.0,
    rotation_degrees: float = 15.0,
    jpeg_quality: int = 30,
) -> str:
    image = _decode_image(image_b64)
    if transform == 'blur':
        image = image.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
        return _encode_image(image, fmt='PNG')
    if transform == 'rotate':
        image = image.rotate(rotation_degrees, expand=True, fillcolor=(255, 255, 255))
        return _encode_image(image, fmt='PNG')
    if transform == 'jpeg':
        return _encode_image(image, fmt='JPEG', quality=jpeg_quality)
    raise ValueError(f'Unknown transform: {transform}')
