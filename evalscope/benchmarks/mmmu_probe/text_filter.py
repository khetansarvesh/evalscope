# Copyright (c) Alibaba, Inc. and its affiliates.
"""Text-only solvability filter via live LLM inference + JSON cache."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import requests

from evalscope.utils.logger import get_logger

logger = get_logger()

TEXT_ONLY_PROMPT = """Answer the following question using ONLY the text below. Do NOT assume any image exists.

Question:
{question}

{options_block}

Reply with ONLY the final answer (letter for multiple choice, short text for open)."""


def _options_block(options: list[str]) -> str:
    if not options:
        return ''
    lines = [f'{chr(ord("A") + i)}. {opt}' for i, opt in enumerate(options)]
    return 'Options:\n' + '\n'.join(lines)


def _normalize_answer(text: str) -> str:
    text = text.strip()
    match = re.findall(r'ANSWER:\s*([A-Ja-j])', text)
    if match:
        return match[-1].upper()
    match = re.search(r'\b([A-J])\b', text)
    if match:
        return match.group(1).upper()
    return text.lower().strip()


class TextOnlyFilter:
    """Drop samples a text-only LLM can answer correctly without the image."""

    def __init__(
        self,
        *,
        model: str = 'gpt-4o-mini',
        api_key: str | None = None,
        cache_path: str | Path | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get('OPENAI_API_KEY') or os.environ.get('OPENAI_API_KEY_GPT')
        self.cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        if self.cache_path and self.cache_path.exists():
            raw = json.loads(self.cache_path.read_text())
            # Ignore legacy heuristic cache entries; re-run live inference for those keys.
            self._cache = {
                key: value
                for key, value in raw.items()
                if isinstance(value, dict) and value.get('mode') == 'live'
            }

    def _require_api_key(self) -> None:
        if not self.api_key:
            raise RuntimeError(
                'OPENAI_API_KEY is required for the text-only filter. '
                'Set it in the environment before running the pipeline.'
            )

    def _cache_key(self, sample: dict[str, Any]) -> str:
        return f"{sample.get('subject')}::{sample.get('local_index')}"

    def _save_cache(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache, indent=2))

    def _call_openai(self, sample: dict[str, Any]) -> tuple[str, bool]:
        self._require_api_key()
        payload = {
            'model': self.model,
            'messages': [
                {
                    'role': 'user',
                    'content': TEXT_ONLY_PROMPT.format(
                        question=sample.get('question_text', ''),
                        options_block=_options_block(sample.get('options') or []),
                    ),
                }
            ],
            'max_tokens': 32,
            'temperature': 0,
        }
        response = requests.post(
            'https://api.openai.com/v1/chat/completions',
            headers={'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'},
            json=payload,
            timeout=45,
        )
        response.raise_for_status()
        text = response.json()['choices'][0]['message']['content']
        pred = _normalize_answer(text)
        target = _normalize_answer(str(sample.get('target', '')))
        correct = pred == target
        return pred, correct

    def evaluate_sample(self, sample: dict[str, Any]) -> dict[str, Any]:
        key = self._cache_key(sample)
        if key in self._cache:
            return self._cache[key]

        pred, correct = self._call_openai(sample)
        result = {
            'mode': 'live',
            'text_only_prediction': pred,
            'text_only_correct': correct,
            'vision_critical': not correct,
        }

        self._cache[key] = result
        self._save_cache()
        return result

    def filter_samples(
        self,
        samples: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        self._require_api_key()
        kept: list[dict[str, Any]] = []
        dropped: list[dict[str, Any]] = []
        for sample in samples:
            info = self.evaluate_sample(sample)
            enriched = {**sample, 'text_filter': info}
            if info.get('vision_critical', True):
                kept.append(enriched)
            else:
                dropped.append(enriched)
        logger.info(
            f'Text filter: kept {len(kept)}/{len(samples)} vision-critical samples '
            f'(dropped {len(dropped)})'
        )
        return kept, dropped
