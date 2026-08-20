"""
Dataset loader — HuggingFace ai4bharat/MSMARCO-XI.

Actual schema (from dataset card):
  query          (str)  — translated search query
  Answer         (str)  — translated answer
  query_id       (int)  — unique query identifier
  query_type     (str)  — query category
  passages       (dict) — {
      is_selected        (list[int])  — 1 = selected passage
      English_passages   (list[str])  — original English passages
      Translated_passages(list[str])  — translated passages
  }
  Eng_Query      (str)  — original English query
  Eng_Answer     (str)  — original English answer
  source_lang    (str)  — e.g. "eng_Latn"
  target_lang    (str)  — e.g. "hin_Deva"
  meta           (dict) — translation model metadata

Ingestion strategy:
  - Index Translated_passages (native-language text for multilingual retrieval)
  - Also index English_passages for cross-lingual queries
  - Use query_id + passage_index as document_id for reproducibility
  - Deduplicate by content hash across rows
"""
from __future__ import annotations

import hashlib
import os
from typing import Iterator

from datasets import load_dataset


def load_records(
    lang: str | None = None,
    dev_mode: bool | None = None,
    dev_sample_size: int | None = None,
    include_english: bool = True,
) -> Iterator[dict]:
    """
    Yields cleaned, deduplicated passage records from MSMARCO-XI.

    Each record:
        document_id  str   — "{query_id}_{passage_idx}_{lang_tag}"
        language     str   — language subset code (e.g. "hi")
        title        str   — the translated query (used as passage heading)
        text         str   — the passage text (translated or English)
        is_selected  bool  — whether this passage was marked as answer-relevant
        query_id     int   — original MSMARCO query_id
    """
    lang = lang or os.getenv("DATASET_SUBSET", "hi")
    if dev_mode is None:
        dev_mode = os.getenv("DEV_MODE", "true").lower() == "true"
    if dev_sample_size is None:
        dev_sample_size = int(os.getenv("DEV_SAMPLE_SIZE", 200))

    split = f"train[:{dev_sample_size}]" if dev_mode else "train"

    print(f"Loading MSMARCO-XI [{lang}] split={split!r}…")
    ds = load_dataset(
        "ai4bharat/MSMARCO-XI",
        lang,
        split=split,
        trust_remote_code=True,
    )

    seen: set[str] = set()
    yielded = 0

    for row in ds:
        query_id = row.get("query_id", 0)
        query_text = (row.get("query") or "").strip()
        passages_dict = row.get("passages") or {}

        translated = passages_dict.get("Translated_passages") or []
        english = passages_dict.get("English_passages") or []
        is_selected_flags = passages_dict.get("is_selected") or []

        # Pad flags list if shorter than passages
        def selected(i: int) -> bool:
            try:
                return bool(is_selected_flags[i])
            except IndexError:
                return False

        # Index translated passages (primary — native language)
        for i, text in enumerate(translated):
            text = (text or "").strip()
            if not text or len(text) < 20:
                continue
            content_hash = hashlib.sha256(text.encode()).hexdigest()
            if content_hash in seen:
                continue
            seen.add(content_hash)
            yield {
                "document_id": f"{query_id}_{i}_t",
                "language": lang,
                "title": query_text,
                "text": text,
                "is_selected": selected(i),
                "query_id": query_id,
            }
            yielded += 1

        # Optionally also index English passages (for cross-lingual queries)
        if include_english:
            for i, text in enumerate(english):
                text = (text or "").strip()
                if not text or len(text) < 20:
                    continue
                content_hash = hashlib.sha256(text.encode()).hexdigest()
                if content_hash in seen:
                    continue
                seen.add(content_hash)
                yield {
                    "document_id": f"{query_id}_{i}_en",
                    "language": "en",
                    "title": row.get("Eng_Query", query_text),
                    "text": text,
                    "is_selected": selected(i),
                    "query_id": query_id,
                }
                yielded += 1

    print(f"Loaded {yielded} unique passages (lang={lang}, dev_mode={dev_mode})")
