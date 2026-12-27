"""Hybrid inference: CyberBERT NER + regex indicators -> structured JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer, PreTrainedTokenizerBase

from labels import ID2LABEL, IGNORE_INDEX
from regex_extractor import extract_all_structured
from utils import merge_dict_lists, normalize_report_text, write_json


def _decode_spans_from_labels(
    text: str,
    offsets: Sequence[Tuple[int, int]],
    label_ids: Sequence[int],
) -> Dict[str, List[Tuple[int, int, str]]]:
    """Decode token BIO labels into character spans grouped by entity type."""
    active: Optional[Tuple[str, int, int]] = None  # (etype, t_start, last_end)
    spans_by_type: Dict[str, List[Tuple[int, int, str]]] = {
        "VULN_TYPE": [],
        "CVE_ID": [],
        "IMPACT": [],
        "SEVERITY": [],
    }

    def flush() -> None:
        nonlocal active
        if active is None:
            return
        et, ts, te = active
        if et in spans_by_type and ts < te:
            spans_by_type[et].append((ts, te, text[ts:te]))
        active = None

    for lab_id, (start, end) in zip(label_ids, offsets):
        if start == end:
            continue
        if start is None or end is None:
            continue
        if start >= len(text):
            continue

        name = ID2LABEL.get(int(lab_id), "O")
        if name == "O":
            flush()
            continue

        if name.startswith("B-"):
            flush()
            et = name[2:]
            active = (et, start, end)
        elif name.startswith("I-"):
            et = name[2:]
            if active is None or active[0] != et:
                flush()
                active = (et, start, end)
            else:
                _, ts, _ = active
                active = (et, ts, end)
        else:
            flush()

    flush()
    return spans_by_type


def _sliding_windows(
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    max_length: int,
    stride: int,
) -> Tuple[Dict[str, torch.Tensor], List[List[Tuple[int, int]]]]:
    """Tokenize long texts with strided windows."""
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        stride=stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding=False,
        return_tensors="pt",
    )
    offsets_batches = enc.pop("offset_mapping")
    # overflow_to_sample_mapping exists for batch - here single string
    return enc, offsets_batches


def predict_entities(
    model: AutoModelForTokenClassification,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    max_length: int = 512,
    stride: int = 64,
    device: Optional[torch.device] = None,
) -> Dict[str, List[Tuple[int, int, str]]]:
    """Run the model over ``text`` and return typed span lists (char offsets)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    text = normalize_report_text(text)
    enc, offsets_batches = _sliding_windows(tokenizer, text, max_length, stride)

    merged: Dict[str, List[Tuple[int, int, str]]] = {
        "VULN_TYPE": [],
        "CVE_ID": [],
        "IMPACT": [],
        "SEVERITY": [],
    }

    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]

    for row in range(input_ids.shape[0]):
        batch = {
            "input_ids": input_ids[row : row + 1].to(device),
            "attention_mask": attention_mask[row : row + 1].to(device),
        }
        with torch.no_grad():
            logits = model(**batch).logits
        pred_ids = torch.argmax(logits, dim=-1)[0].tolist()
        offsets = [tuple(int(x) for x in o) for o in offsets_batches[row].tolist()]
        decoded = _decode_spans_from_labels(text, offsets, pred_ids)
        for k, vals in decoded.items():
            merged[k].extend(vals)

    # Deduplicate spans globally
    deduped: Dict[str, List[Tuple[int, int, str]]] = {}
    for k, items in merged.items():
        seen: set[Tuple[int, int, str]] = set()
        out: List[Tuple[int, int, str]] = []
        for tup in sorted(items, key=lambda x: (x[0], x[1], x[2])):
            key = (tup[0], tup[1], tup[2])
            if key not in seen:
                seen.add(key)
                out.append(tup)
        deduped[k] = out
    return deduped


def _dedupe_ci_preserve_order(items: List[str]) -> List[str]:
    seen: set[str] = set()
    out: List[str] = []
    for x in items:
        k = x.strip().casefold()
        if not k:
            continue
        if k not in seen:
            seen.add(k)
            out.append(x.strip())
    return out


def structured_hybrid_output(
    ner_spans: Dict[str, List[Tuple[int, int, str]]],
    regex_hits: Dict[str, List[str]],
) -> Dict[str, List[str]]:
    """Merge NER and regex outputs into the project JSON schema."""
    out: Dict[str, List[str]] = {
        "cve_ids": [],
        "vulnerability_types": [],
        "severity": [],
        "impacts": [],
        "ips": [],
        "urls": [],
        "domains": [],
        "ports": [],
    }

    for _, _, surface in ner_spans.get("CVE_ID", []):
        out["cve_ids"].append(surface.strip())

    for _, _, surface in ner_spans.get("VULN_TYPE", []):
        out["vulnerability_types"].append(surface.strip())

    for _, _, surface in ner_spans.get("SEVERITY", []):
        out["severity"].append(surface.strip())

    for _, _, surface in ner_spans.get("IMPACT", []):
        out["impacts"].append(surface.strip())

    merge_dict_lists(out, regex_hits)

    out["cve_ids"] = _dedupe_ci_preserve_order(out["cve_ids"])
    out["vulnerability_types"] = _dedupe_ci_preserve_order(out["vulnerability_types"])
    out["severity"] = _dedupe_ci_preserve_order(out["severity"])
    out["impacts"] = _dedupe_ci_preserve_order(out["impacts"])
    out["ips"] = _dedupe_ci_preserve_order(out["ips"])
    out["urls"] = _dedupe_ci_preserve_order(out["urls"])
    out["domains"] = _dedupe_ci_preserve_order(out["domains"])
    out["ports"] = _dedupe_ci_preserve_order(out["ports"])

    return out


def run_inference_file(
    model_dir: Path,
    input_path: Path,
    output_path: Path,
    max_length: int,
    stride: int,
) -> Dict[str, Any]:
    """Run hybrid extraction on a plain-text report file."""
    text = input_path.read_text(encoding="utf-8", errors="replace")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(str(model_dir))

    ner = predict_entities(model, tokenizer, text, max_length=max_length, stride=stride)
    regex_hits = extract_all_structured(text, filter_domain_fp=True, strict_ports=True)
    structured = structured_hybrid_output(ner, regex_hits)
    write_json(output_path, structured)
    return structured


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hybrid cyber entity extraction inference.")
    p.add_argument("--model_dir", type=Path, required=True)
    p.add_argument("--report_text_file", type=Path, required=True)
    p.add_argument("--output_json", type=Path, default=Path("outputs/prediction.json"))
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--stride", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    result = run_inference_file(args.model_dir, args.report_text_file, args.output_json, args.max_length, args.stride)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
