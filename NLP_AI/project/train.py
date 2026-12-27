"""Fine-tune CyberBERT for token classification (BIO NER)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import evaluate
import numpy as np
import torch
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

from labels import ID2LABEL, LABEL2ID, LABELS
from preprocessing import build_dataset_dict, load_processed_reports, train_val_test_split
from utils import set_seed, write_json


def _build_compute_metrics():
    metric = evaluate.load("seqeval")

    def compute_metrics(eval_pred: Tuple[np.ndarray, np.ndarray]) -> Dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)

        true_preds: List[List[str]] = []
        true_labs: List[List[str]] = []

        for pred_row, lab_row in zip(predictions, labels):
            p_chunks: List[str] = []
            l_chunks: List[str] = []
            for p, l in zip(pred_row, lab_row):
                if l == -100:
                    continue
                p_chunks.append(ID2LABEL[int(p)])
                l_chunks.append(ID2LABEL[int(l)])
            true_preds.append(p_chunks)
            true_labs.append(l_chunks)

        results: Dict[str, Any] = metric.compute(predictions=true_preds, references=true_labs)
        return {
            "precision": float(results.get("overall_precision", 0.0)),
            "recall": float(results.get("overall_recall", 0.0)),
            "f1": float(results.get("overall_f1", 0.0)),
            "accuracy": float(results.get("overall_accuracy", 0.0)),
        }

    return compute_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train CyberBERT token classifier for cyber NER.")
    p.add_argument("--processed_json", type=Path, required=True, help="Path to processed_reports.json")
    p.add_argument(
        "--raw_text_dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory of ``{report_stem}.txt`` files aligned to the ``file`` field.",
    )
    p.add_argument(
        "--raw_pdf_dir",
        type=Path,
        default=None,
        help="Directory of PDF reports; text is extracted and cached under ``--raw_text_dir``.",
    )
    p.add_argument(
        "--allow_synthetic_fallback",
        action="store_true",
        help="If no raw text/PDF, build text from JSON labels (last resort).",
    )
    p.add_argument(
        "--fuzzy_threshold",
        type=float,
        default=0.88,
        help="Fuzzy match ratio (0=off) for labels not found literally in text.",
    )
    p.add_argument(
        "--coverage_report",
        type=Path,
        default=Path("data/processed/coverage_report.json"),
        help="Write dataset coverage / skip statistics here.",
    )
    p.add_argument("--output_dir", type=Path, default=Path("models/cyberbert-ner"))
    p.add_argument("--processed_dataset_dir", type=Path, default=Path("data/processed/dataset"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=float, default=3.0)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--model_name", type=str, default="jackaduma/CyberBERT-NER")
    p.add_argument("--stride", type=int, default=64, help="Stride for long-report windowing.")
    p.add_argument("--save_dataset", action="store_true")
    p.add_argument("--load_dataset", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label={int(k): v for k, v in ID2LABEL.items()},
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    if args.load_dataset and args.processed_dataset_dir.exists():
        from datasets import DatasetDict

        dataset = DatasetDict.load_from_disk(str(args.processed_dataset_dir))
    else:
        examples = load_processed_reports(
            args.processed_json,
            raw_text_dir=args.raw_text_dir,
            raw_pdf_dir=args.raw_pdf_dir,
            allow_synthetic_fallback=args.allow_synthetic_fallback,
            fuzzy_threshold=args.fuzzy_threshold,
            coverage_report_path=args.coverage_report,
        )
        if not examples:
            raise RuntimeError(
                "No training examples produced. Run: python prepare_data.py --raw_pdf_dir ... "
                "or add .txt under --raw_text_dir, or use --allow_synthetic_fallback. "
                f"See coverage report: {args.coverage_report}"
            )
        train_ex, val_ex, test_ex = train_val_test_split(examples, args.seed)
        dataset = build_dataset_dict(
            train_ex, val_ex, test_ex, tokenizer, args.max_length, stride=args.stride
        )
        if args.save_dataset:
            dataset.save_to_disk(str(args.processed_dataset_dir))

    data_collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=50,
        save_total_limit=2,
        report_to=[],
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=_build_compute_metrics(),
    )

    trainer.train()

    metrics = trainer.evaluate(dataset["test"])
    write_json(args.output_dir / "test_metrics.json", metrics)

    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    label_map_path = args.output_dir / "label_map.json"
    write_json(
        label_map_path,
        {"labels": LABELS, "label2id": LABEL2ID, "id2label": {str(k): v for k, v in ID2LABEL.items()}},
    )


if __name__ == "__main__":
    main()
