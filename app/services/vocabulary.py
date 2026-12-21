"""Self-contained 100-word Arabic vocabulary loader, lookup, and search helpers."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

from app import config

_ARABIC_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
_ALEF_VARIANTS = str.maketrans({"إ": "ا", "أ": "ا", "آ": "ا", "ٱ": "ا"})


class VocabularyEntry(TypedDict):
    class_index: int
    arabic: str
    vocalised: str
    transliteration: str
    english: str


def _normalize_search_text(text: str) -> str:
    """Fold case, Arabic diacritics, and alef variants for forgiving search."""
    stripped = _ARABIC_DIACRITICS.sub("", text.strip())
    return stripped.translate(_ALEF_VARIANTS).lower()


@lru_cache(maxsize=2)
def load_vocabulary(path: Path | None = None) -> tuple[VocabularyEntry, ...]:
    """Load and validate the 100-class vocabulary preserving training label order."""
    vocab_path = path or config.VOCABULARY_PATH
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or len(raw) != 100:
        raise ValueError(f"Vocabulary must contain exactly 100 entries: {vocab_path}")

    entries: list[VocabularyEntry] = []
    seen_labels: set[str] = set()
    for expected_index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Vocabulary entry {expected_index} must be a JSON object")
        idx = item.get("class_index")
        if idx != expected_index:
            raise ValueError(
                f"Vocabulary class_index mismatch at position {expected_index}: got {idx!r}"
            )
        for field in ("arabic", "vocalised", "transliteration", "english"):
            val = item.get(field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Vocabulary entry {expected_index} missing '{field}'")
        arabic = item["arabic"]
        if arabic in seen_labels:
            raise ValueError(f"Duplicate Arabic label in vocabulary: {arabic}")
        seen_labels.add(arabic)
        entries.append(
            VocabularyEntry(
                class_index=expected_index,
                arabic=arabic,
                vocalised=item["vocalised"],
                transliteration=item["transliteration"],
                english=item["english"],
            )
        )
    return tuple(entries)


def get_entry_by_index(
    class_index: int,
    entries: tuple[VocabularyEntry, ...] | None = None,
) -> VocabularyEntry:
    """Return the vocabulary entry for a 0-based training class index."""
    vocab = entries if entries is not None else load_vocabulary()
    if not 0 <= class_index < len(vocab):
        raise IndexError(f"Class index {class_index} out of range [0, {len(vocab) - 1}]")
    return vocab[class_index]


def get_entry_by_arabic(
    arabic_word: str,
    entries: tuple[VocabularyEntry, ...] | None = None,
) -> VocabularyEntry | None:
    """Look up an entry by exact Arabic training label."""
    vocab = entries if entries is not None else load_vocabulary()
    for entry in vocab:
        if entry["arabic"] == arabic_word:
            return entry
    return None


def search_vocabulary(
    query: str,
    entries: tuple[VocabularyEntry, ...] | None = None,
) -> list[VocabularyEntry]:
    """Filter vocabulary entries across index, Arabic, vocalised, transliteration, and English."""
    vocab = entries if entries is not None else load_vocabulary()
    cleaned = (query or "").strip()
    if not cleaned:
        return list(vocab)
    norm = _normalize_search_text(cleaned)
    raw_lower = cleaned.lower()
    matches: list[VocabularyEntry] = []
    for entry in vocab:
        if (
            raw_lower == str(entry["class_index"])
            or raw_lower in str(entry["class_index"])
            or norm in _normalize_search_text(entry["arabic"])
            or norm in _normalize_search_text(entry["vocalised"])
            or raw_lower in entry["transliteration"].lower()
            or raw_lower in entry["english"].lower()
        ):
            matches.append(entry)
    return matches


def vocabulary_rows(entries: list[VocabularyEntry] | tuple[VocabularyEntry, ...]) -> list[list[object]]:
    """Format entries as table rows for Gradio Dataframe display."""
    return [
        [
            entry["class_index"],
            entry["arabic"],
            entry["vocalised"],
            entry["transliteration"],
            entry["english"],
        ]
        for entry in entries
    ]
