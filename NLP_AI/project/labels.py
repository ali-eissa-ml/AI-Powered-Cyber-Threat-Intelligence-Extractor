"""Label schema for cybersecurity NER (BIO tagging)."""

from __future__ import annotations

from typing import Dict, Final, List, Optional, Tuple

ENTITY_TYPES: Final[Tuple[str, ...]] = (
    "VULN_TYPE",
    "CVE_ID",
    "IMPACT",
    "SEVERITY",
)


def build_label_lists() -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    """Construct ordered label list and bidirectional mappings.

    Returns:
        labels: Ordered label strings (O, then all B-*, then all I-*).
        label2id: Mapping from label string to integer id.
        id2label: Mapping from integer id to label string.
    """
    labels: List[str] = ["O"]
    for ent in ENTITY_TYPES:
        labels.append(f"B-{ent}")
    for ent in ENTITY_TYPES:
        labels.append(f"I-{ent}")
    label2id: Dict[str, int] = {lab: i for i, lab in enumerate(labels)}
    id2label: Dict[int, str] = {i: lab for lab, i in label2id.items()}
    return labels, label2id, id2label


LABELS, LABEL2ID, ID2LABEL = build_label_lists()
IGNORE_INDEX: Final[int] = -100


def entity_type_from_label(label: str) -> Optional[str]:
    """Return canonical entity type for a BIO label, or None for ``O``."""
    if label == "O" or label in ("PAD", "X"):
        return None
    if label.startswith("B-") or label.startswith("I-"):
        return label[2:]
    return None


def is_begin_label(label: str) -> bool:
    """Return True if label is an entity-begin tag."""
    return label.startswith("B-")


def is_inside_label(label: str) -> bool:
    """Return True if label is an entity-inside tag."""
    return label.startswith("I-")
