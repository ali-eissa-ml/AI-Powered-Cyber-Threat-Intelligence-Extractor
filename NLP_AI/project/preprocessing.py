"""Dataset construction: span alignment, BIO tagging, and HuggingFace datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional, Sequence, Tuple

from datasets import Dataset, DatasetDict
from transformers import PreTrainedTokenizerBase

from labels import IGNORE_INDEX, LABEL2ID, LABELS
from span_matching import find_cve_spans, find_phrase_spans
from text_loader import resolve_report_text
from utils import ensure_list_str, normalize_report_text, read_json, write_json


# Higher number wins when resolving overlapping spans.
_TYPE_PRIORITY: Dict[str, int] = {
    "CVE_ID": 40,
    "SEVERITY": 30,
    "VULN_TYPE": 20,
    "IMPACT": 10,
}


@dataclass(frozen=True)
class Span:
    """Character span (inclusive start, exclusive end) with entity type."""

    start: int
    end: int
    entity_type: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("Invalid span bounds")


def _dedupe_spans(spans: List[Span]) -> List[Span]:
    """Remove exact duplicate spans."""
    seen: set[Tuple[int, int, str]] = set()
    out: List[Span] = []
    for sp in spans:
        key = (sp.start, sp.end, sp.entity_type)
        if key not in seen:
            seen.add(key)
            out.append(sp)
    return out


def _resolve_overlaps(spans: List[Span]) -> List[Span]:
    """Resolve overlapping spans using type priority and span length."""
    if not spans:
        return []

    chosen: List[Span] = []
    # Second pass: sort by priority then length then start for greedy packing
    ordered = sorted(spans, key=lambda s: (-_TYPE_PRIORITY.get(s.entity_type, 0), -(s.end - s.start), s.start))

    for sp in ordered:
        conflict = False
        for ex in chosen:
            if not (sp.end <= ex.start or sp.start >= ex.end):
                conflict = True
                break
        if not conflict:
            chosen.append(sp)
    chosen.sort(key=lambda s: (s.start, s.end))
    return chosen


def spans_to_char_label_ids(text: str, spans: Sequence[Span]) -> List[int]:
    """Convert spans to per-character label ids (BIO)."""
    n = len(text)
    char_ids = [LABEL2ID["O"]] * n
    resolved = _resolve_overlaps(list(spans))

    for sp in resolved:
        if sp.start >= n or sp.end > n:
            continue
        et = sp.entity_type
        b_lab = f"B-{et}"
        i_lab = f"I-{et}"
        if b_lab not in LABEL2ID or i_lab not in LABEL2ID:
            continue
        char_ids[sp.start] = LABEL2ID[b_lab]
        for i in range(sp.start + 1, sp.end):
            if i < n:
                char_ids[i] = LABEL2ID[i_lab]
    return char_ids


def extract_spans_from_record(
    record: Dict[str, Any],
    *,
    fuzzy_threshold: float = 0.88,
) -> List[Span]:
    """Build candidate spans from structured fields of one processed report."""
    spans: List[Span] = []
    txt = record.get("_working_text", "")

    for vuln in ensure_list_str(record.get("vulnerabilities")):
        for s, e in find_phrase_spans(txt, vuln, fuzzy_threshold=fuzzy_threshold):
            spans.append(Span(s, e, "VULN_TYPE"))

    for imp in ensure_list_str(record.get("impact")):
        for s, e in find_phrase_spans(txt, imp, fuzzy_threshold=fuzzy_threshold):
            spans.append(Span(s, e, "IMPACT"))

    for cve in ensure_list_str(record.get("cves")):
        for s, e in find_cve_spans(txt, cve):
            spans.append(Span(s, e, "CVE_ID"))

    for sev in ensure_list_str(record.get("severity")) + ensure_list_str(record.get("risk_level")):
        for s, e in find_phrase_spans(txt, sev, fuzzy_threshold=fuzzy_threshold, severity=True):
            spans.append(Span(s, e, "SEVERITY"))

    return _dedupe_spans(spans)


def align_token_labels(
    offsets: List[Optional[Tuple[int, int]]],
    char_label_ids: List[int],
    text_len: int,
) -> List[int]:
    """Map character-level BIO ids to subword tokens (HF convention)."""
    labels: List[int] = []
    previous_word_end: Optional[int] = None

    for idx, offset in enumerate(offsets):
        if offset is None:
            labels.append(IGNORE_INDEX)
            continue
        start, end = offset
        if start is None or end is None:
            labels.append(IGNORE_INDEX)
            continue
        # Special tokens [CLS], [SEP] often (0,0)
        if start == end:
            labels.append(IGNORE_INDEX)
            continue
        if start >= text_len:
            labels.append(IGNORE_INDEX)
            continue

        # Continuation subword of same word: mask from loss
        if previous_word_end is not None and start == previous_word_end:
            labels.append(IGNORE_INDEX)
            previous_word_end = end
            continue

        lab = char_label_ids[start] if start < len(char_label_ids) else LABEL2ID["O"]
        labels.append(lab)
        previous_word_end = end

    # Coerce illegal I- starts at token boundaries
    prev_non_ignore = IGNORE_INDEX
    for i, lab in enumerate(labels):
        if lab == IGNORE_INDEX:
            continue
        name = LABELS[lab] if 0 <= lab < len(LABELS) else "O"
        if name.startswith("I-"):
            ok = False
            if prev_non_ignore != IGNORE_INDEX:
                p_name = LABELS[prev_non_ignore] if 0 <= prev_non_ignore < len(LABELS) else "O"
                if p_name == f"B-{name[2:]}" or p_name == name:
                    ok = True
            if not ok:
                b_name = f"B-{name[2:]}"
                if b_name in LABEL2ID:
                    labels[i] = LABEL2ID[b_name]
                    lab = labels[i]
        prev_non_ignore = lab

    return labels


def expand_examples_to_token_rows(
    examples: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    stride: int,
) -> List[Dict[str, Any]]:
    """Expand long reports into strided token windows with aligned labels."""
    rows: List[Dict[str, Any]] = []
    for ex in examples:
        text = ex["tokens_text"]
        char_ids = ex["char_label_ids"]
        text_len = ex["text_length"]
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding=False,
        )
        n_parts = len(enc["input_ids"])
        for w in range(n_parts):
            offs = enc["offset_mapping"][w]
            labs = align_token_labels(list(offs), char_ids, text_len)
            rows.append(
                {
                    "input_ids": enc["input_ids"][w],
                    "attention_mask": enc["attention_mask"][w],
                    "labels": labs,
                    "id": f"{ex['id']}::win{w}",
                }
            )
    return rows


def build_examples_from_processed_json(
    records: Sequence[MutableMapping[str, Any]],
    raw_text_dir: Optional[Path] = None,
    raw_pdf_dir: Optional[Path] = None,
    allow_synthetic_fallback: bool = False,
    fuzzy_threshold: float = 0.88,
    min_labels_matched: int = 1,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Create training examples and a coverage statistics dict."""
    examples: List[Dict[str, Any]] = []
    stats: Dict[str, Any] = {
        "total_records": len(records),
        "used": 0,
        "skipped_no_text": [],
        "skipped_low_alignment": [],
        "by_source": {},
        "unmatched_labels": [],
    }

    for rec in records:
        if not isinstance(rec, dict):
            continue
        text, source = resolve_report_text(
            rec,
            raw_text_dir=raw_text_dir,
            raw_pdf_dir=raw_pdf_dir,
            allow_synthetic_fallback=allow_synthetic_fallback,
        )
        text = normalize_report_text(text)
        rec_id = f"{rec.get('company', 'unknown')}::{rec.get('file', 'unknown')}"

        if not text:
            stats["skipped_no_text"].append(rec_id)
            continue

        stats["by_source"][source] = stats["by_source"].get(source, 0) + 1

        working = dict(rec)
        working["_working_text"] = text
        spans = extract_spans_from_record(working, fuzzy_threshold=fuzzy_threshold)
        char_ids = spans_to_char_label_ids(text, spans)

        label_count = (
            len(ensure_list_str(rec.get("vulnerabilities")))
            + len(ensure_list_str(rec.get("impact")))
            + len(ensure_list_str(rec.get("cves")))
            + len(ensure_list_str(rec.get("severity")))
        )
        if label_count > 0 and len(spans) < min_labels_matched:
            stats["skipped_low_alignment"].append(rec_id)
            stats["unmatched_labels"].append(
                {"id": rec_id, "source": source, "spans_found": len(spans), "labels_in_json": label_count}
            )
            continue

        examples.append(
            {
                "tokens_text": text,
                "char_label_ids": char_ids,
                "text_length": len(text),
                "id": rec_id,
                "text_source": source,
                "span_count": len(spans),
            }
        )
        stats["used"] += 1

    stats["examples_built"] = len(examples)
    return examples, stats


def train_val_test_split(
    examples: List[Dict[str, Any]],
    seed: int,
    ratios: Tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Randomly split examples into train/validation/test subsets."""
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    rng = __import__("random").Random(seed)
    idxs = list(range(len(examples)))
    rng.shuffle(idxs)

    n = len(idxs)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    train_i = idxs[:n_train]
    val_i = idxs[n_train : n_train + n_val]
    test_i = idxs[n_train + n_val :]

    def pick(idxs_sel: List[int]) -> List[Dict[str, Any]]:
        return [examples[i] for i in idxs_sel]

    return pick(train_i), pick(val_i), pick(test_i)


def build_dataset_dict(
    train: List[Dict[str, Any]],
    val: List[Dict[str, Any]],
    test: List[Dict[str, Any]],
    tokenizer: PreTrainedTokenizerBase,
    max_length: int,
    stride: int = 64,
) -> DatasetDict:
    """Create a ``DatasetDict`` with token-aligned labels and long-text striding."""
    train_rows = expand_examples_to_token_rows(train, tokenizer, max_length, stride)
    val_rows = expand_examples_to_token_rows(val, tokenizer, max_length, stride)
    test_rows = expand_examples_to_token_rows(test, tokenizer, max_length, stride)
    return DatasetDict(
        {
            "train": Dataset.from_list(train_rows),
            "validation": Dataset.from_list(val_rows),
            "test": Dataset.from_list(test_rows),
        }
    )


def load_processed_reports(
    json_path: Path,
    raw_text_dir: Optional[Path] = None,
    raw_pdf_dir: Optional[Path] = None,
    allow_synthetic_fallback: bool = False,
    fuzzy_threshold: float = 0.88,
    coverage_report_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Load ``processed_reports.json`` and materialize text-aligned examples."""
    data = read_json(json_path)
    if not isinstance(data, list):
        raise ValueError("processed_reports.json must contain a JSON array")
    examples, stats = build_examples_from_processed_json(
        data,
        raw_text_dir=raw_text_dir,
        raw_pdf_dir=raw_pdf_dir,
        allow_synthetic_fallback=allow_synthetic_fallback,
        fuzzy_threshold=fuzzy_threshold,
    )
    if coverage_report_path is not None:
        write_json(coverage_report_path, stats)
    return examples
