# Copyright (c) Alibaba, Inc. and its affiliates.
"""Load MMMU evaluation JSONL (predictions + reviews) into unified samples."""

from __future__ import annotations

import ast
import glob
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from evalscope.utils.logger import get_logger

logger = get_logger()

IMAGE_DATA_URI_RE = re.compile(
    r'!\[image\]\(data:image/[^;]+;base64,([A-Za-z0-9+/=]+)\)',
)


@dataclass(frozen=True)
class MMMUSample:
    global_index: int
    local_index: int
    subject: str
    model: str
    question_type: str
    subfield: str
    img_type: str
    topic_difficulty: str
    target: str
    acc: float | None
    question_text: str
    options: list[str]
    messages: list[dict[str, Any]]
    prediction: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            'global_index': self.global_index,
            'local_index': self.local_index,
            'subject': self.subject,
            'model': self.model,
            'question_type': self.question_type,
            'subfield': self.subfield,
            'img_type': self.img_type,
            'topic_difficulty': self.topic_difficulty,
            'target': self.target,
            'acc': self.acc,
            'question_text': self.question_text,
            'options': self.options,
            'messages': self.messages,
            'prediction': self.prediction,
        }


def _subject_from_filename(path: Path) -> str:
    name = path.stem
    if name.startswith('mmmu_'):
        return name[len('mmmu_') :]
    return name


def _normalize_input_text(input_text: str) -> str:
    text = str(input_text or '')
    if '**User**:' in text:
        text = text.split('**User**:', 1)[1]
    return text.strip()


def _extract_question_text(input_text: str) -> str:
    text = _normalize_input_text(input_text)
    text = IMAGE_DATA_URI_RE.sub('', text)
    return text.strip()


def _build_user_messages(input_text: str) -> list[dict[str, Any]]:
    """Reconstruct the original user prompt (text + embedded images) from review input."""
    content = _normalize_input_text(input_text)
    if not content:
        return []
    return [{'role': 'user', 'content': content}]


def _parse_img_type(raw: str) -> str:
    if not raw:
        return ''
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return ' '.join(str(x) for x in parsed)
    except (SyntaxError, ValueError):
        pass
    return raw


def _load_jsonl(path: Path) -> dict[int, dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[int(row['index'])] = row
    return rows


def load_mmmu_eval_dataset(
    data_dir: str | Path,
    *,
    predictions_subdir: str = 'predictions',
    reviews_subdir: str = 'reviews',
) -> list[MMMUSample]:
    """Load joined prediction/review rows from Evals/MMMU layout."""
    root = Path(data_dir)
    pred_dir = root / predictions_subdir
    rev_dir = root / reviews_subdir
    if not pred_dir.exists():
        raise FileNotFoundError(f'Predictions directory not found: {pred_dir}')

    pred_files = sorted(pred_dir.glob('mmmu_*.jsonl'))
    if not pred_files:
        pred_files = sorted(pred_dir.glob('*.jsonl'))
    if not pred_files:
        raise FileNotFoundError(f'No prediction JSONL files in {pred_dir}')

    samples: list[MMMUSample] = []
    global_index = 0

    for pred_path in pred_files:
        subject = _subject_from_filename(pred_path)
        rev_path = rev_dir / pred_path.name
        reviews = _load_jsonl(rev_path) if rev_path.exists() else {}

        with open(pred_path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                pred = json.loads(line)
                local_index = int(pred['index'])
                review = reviews.get(local_index, {})
                metadata = pred.get('metadata') or review.get('sample_score', {}).get('score', {}).get(
                    'sample_metadata', {}
                )
                if not metadata and 'metadata' in pred:
                    metadata = pred['metadata']

                score_block = review.get('sample_score', {}).get('score', {})
                acc = None
                if isinstance(score_block.get('value'), dict):
                    acc = score_block['value'].get('acc')

                input_text = str(review.get('input', '') or '')
                question_text = _extract_question_text(input_text)
                user_messages = _build_user_messages(input_text)
                target = review.get('target') or pred.get('target', '')

                sample = MMMUSample(
                    global_index=global_index,
                    local_index=local_index,
                    subject=subject,
                    model=pred.get('model', ''),
                    question_type=str(metadata.get('question_type', '')),
                    subfield=str(metadata.get('subfield', '')),
                    img_type=_parse_img_type(str(metadata.get('img_type', ''))),
                    topic_difficulty=str(metadata.get('topic_difficulty', '')),
                    target=str(target),
                    acc=float(acc) if acc is not None else None,
                    question_text=question_text,
                    options=[],
                    messages=user_messages,
                    prediction=(pred.get('model_output') or {}).get('completion', ''),
                )
                samples.append(sample)
                global_index += 1

    logger.info(f'Loaded {len(samples)} MMMU eval samples from {root}')
    return samples


def iter_base64_images(messages: list[dict[str, Any]]) -> Iterator[str]:
    """Yield base64 payloads embedded in message content."""
    for message in messages:
        content = message.get('content')
        if isinstance(content, str):
            yield from _iter_base64_from_text(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get('type') == 'image_url':
                    url = part.get('image_url', {}).get('url', '')
                    if ';base64,' in url:
                        yield url.split(';base64,', 1)[1]
                elif isinstance(part, dict) and part.get('type') == 'text':
                    yield from _iter_base64_from_text(str(part.get('text', '')))


def _iter_base64_from_text(text: str) -> Iterator[str]:
    for match in IMAGE_DATA_URI_RE.finditer(text):
        yield match.group(1)
