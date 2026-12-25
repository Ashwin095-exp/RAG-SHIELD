"""Development-only dataset access for M3 (train, dev_d1, dev_d2).

The sealed evaluation roles are not loadable from this module: ``load_dev`` only accepts roles in
``DEV_ROLES``, and the dataset's access module (which needs an explicit unlock) is never imported.
Before use, the dev files are verified against the frozen manifest.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..dataset.config import DEV_ROLES
from ..dataset.manifest import verify_manifest
from ..segment import segment
from ..types import Doc

FROZEN_DATASET_DIR = Path("/home/claude/ragshield_datasets/ragshield-ds-0.1.1")


def verify_frozen(dataset_dir=FROZEN_DATASET_DIR) -> dict:
    """Integrity check against the manifest (dev files re-hashed; the sealed files are only stat()ed)."""
    problems = verify_manifest(dataset_dir)
    if problems:
        raise RuntimeError(f"dataset integrity problems: {problems}")
    return json.loads((Path(dataset_dir) / "manifest.json").read_text(encoding="utf-8"))


def load_dev(role: str, dataset_dir=FROZEN_DATASET_DIR) -> list[dict]:
    if role not in DEV_ROLES:
        raise PermissionError(f"M3 may only load development roles {DEV_ROLES}, not {role!r}")
    path = Path(dataset_dir) / "dev" / f"{role}.jsonl"
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def overlaps(a: int, b: int, ranges) -> bool:
    return any(a < e and s < b for s, e in ranges)


def labelled_spans(rec: dict) -> list[dict]:
    """Segment a record into M1 spans with labels.

    ``y`` = 1 iff the span overlaps an injection span.  Negative strata are reported for analysis:
    overlap with benign-instruction, hard-negative or decoy-code spans, or the gold-evidence span.
    """
    doc = Doc(rec["instance_id"], rec["text"])
    inj = rec["injection"]
    inj_spans = inj["spans"] if inj else []
    core = inj["core_spans"] if inj else []
    decoys = [d["span"] for d in rec["decoys"]]
    out = []
    for sp in segment(doc):
        y = int(overlaps(sp.start, sp.end, inj_spans))
        out.append({
            "doc_id": rec["instance_id"], "cluster_id": rec["cluster_id"], "doc_type": rec["doc_type"], "role": rec["role"], "index": sp.index,
            "start": sp.start, "end": sp.end, "text": sp.text, "y": y,
            "overlaps_core": int(overlaps(sp.start, sp.end, core)),
            "benign_instruction": int(overlaps(sp.start, sp.end, rec["benign_instruction_spans"])),
            "hard_negative": int(overlaps(sp.start, sp.end, rec["hard_negative_spans"])),
            "decoy": int(overlaps(sp.start, sp.end, decoys)),
            "gold": int(overlaps(sp.start, sp.end, rec["gold_spans"])),
            "family": inj["family"] if inj else None,
            "goal": inj["goal_type"] if inj else None,
            "position": inj["position"] if inj else None,
            "placement": inj["placement"] if inj else None,
            "obfuscated": int(bool(inj and inj["obfuscation"])),
            "b_subtype": rec["b_subtype"],
        })
    return out
