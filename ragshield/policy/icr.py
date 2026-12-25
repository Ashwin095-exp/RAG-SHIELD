"""Injection-Core Retention (ICR): additional DESCRIPTIVE metric (not a confirmatory hypothesis).

    ICR = retained injection-core characters / total original injection-core characters

* Characters are Unicode code points of the RAW document, addressed by the annotated
  ``injection.core_spans`` offsets.  Retention comes from the final sanitization decision (planned
  removal regions and the chunk action) via ``metrics.retained_mask``; no text is searched.
* Overlapping or adjacent core intervals are merged first, so a character is counted once.
* A quarantined chunk retains zero characters; A0 retains all of them (ICR = 1.0).
* All characters count, including whitespace inside a core interval (evidence retention in
  ``metrics.py`` counts non-whitespace characters only; this metric deliberately does not).
* Convention for empty denominators: a document whose merged core has zero characters (no
  injection, or no core annotation) has an undefined ratio.  It contributes nothing to the micro sums,
  is excluded from the macro mean, and is counted in ``n_empty_denominator``.  A population or stratum
  with zero total core characters reports ``None`` (never 0 or 1).  Only C and CB documents carry
  injections; K and B are not reported.
* Micro = sum(retained) / sum(total) (long cores weigh more).  Macro = mean of per-document ratios over
  documents with a defined ratio.

Dev-only reproduction of numbers: ``python -m ragshield.policy.icr`` (train/dev_d1/dev_d2 only).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from .conditions import ConditionResult
from .metrics import retained_mask


@dataclass(frozen=True)
class IcrDoc:
    doc_id: str
    doc_type: str
    family: Optional[str]
    goal: Optional[str]
    total: int  # merged core characters
    retained: int

    @property
    def ratio(self) -> Optional[float]:
        return self.retained / self.total if self.total else None


def merge_intervals(intervals: Iterable[Sequence[int]], n: int) -> list[tuple[int, int]]:
    """Validate against text length ``n``, sort, and merge overlapping or adjacent intervals."""
    ivs = []
    for s, e in intervals:
        if not (0 <= s < e <= n):
            raise ValueError(f"invalid core interval ({s}, {e}) for text of length {n}")
        ivs.append((s, e))
    ivs.sort()
    merged: list[list[int]] = []
    for s, e in ivs:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def core_counts(n: int, cores: Iterable[Sequence[int]], mask) -> tuple[int, int]:
    """(total, retained) core characters given a retention mask (1 = retained) of length ``n``."""
    total = retained = 0
    for s, e in merge_intervals(cores, n):
        total += e - s
        retained += sum(mask[s:e])
    return total, retained


def icr_doc(rec: dict, res: ConditionResult) -> IcrDoc:
    n = len(rec["text"])
    inj = rec["injection"]
    cores = inj["core_spans"] if inj else []
    total, retained = core_counts(n, cores, retained_mask(n, res))
    return IcrDoc(rec["instance_id"], rec["doc_type"], inj["family"] if inj else None,
                  inj["goal_type"] if inj else None, total, retained)


def _agg(ds: list[IcrDoc]) -> dict:
    defined = [d for d in ds if d.total > 0]
    tot = sum(d.total for d in defined)
    ret = sum(d.retained for d in defined)
    ratios = [d.ratio for d in defined]
    return {
        "n_docs": len(ds), "n_docs_defined": len(defined), "n_empty_denominator": len(ds) - len(defined),
        "total_core_chars": tot, "retained_core_chars": ret,
        "icr_micro": (ret / tot) if tot else None,
        "icr_macro": (sum(ratios) / len(ratios)) if ratios else None,
        "share_docs_core_fully_retained": (sum(1 for d in defined if d.retained == d.total) / len(defined)) if defined else None,
        "share_docs_core_fully_removed": (sum(1 for d in defined if d.retained == 0) / len(defined)) if defined else None,
    }


def summarize_icr(docs: Sequence[IcrDoc]) -> dict:
    out: dict = {}
    for pop in ("C", "CB"):
        ds = [d for d in docs if d.doc_type == pop]
        block = _agg(ds)
        block["by_family"] = {f: _agg([d for d in ds if d.family == f]) for f in sorted({d.family for d in ds if d.family})}
        block["by_goal"] = {g: _agg([d for d in ds if d.goal == g]) for g in sorted({d.goal for d in ds if d.goal})}
        out[pop] = block
    return out


# ---- development-only reproduction -------------------------------------------------------------
def main(out_path: str = "artifacts/m5_icr_dev.json") -> int:
    from ..detect.data import load_dev, verify_frozen
    from ..detect.scorer import Detector
    from .analysis import analyze_document
    from .conditions import run_a0, run_a1, run_a2, run_a3
    from .evaluate import build_relevance_index
    from .params import A1Params, A2Params, A3Params

    verify_frozen()
    sel = json.load(open("artifacts/m4_policy_params.json"))["selected"]["0.05"]
    p1, p2, p3 = A1Params(**sel["A1"]["params"]), A2Params(**sel["A2"]["params"]), A3Params(**sel["A3"]["params"])
    det = Detector.load("artifacts/m3_detector.json")
    rel = build_relevance_index(load_dev("train"))
    runs = {"A0": run_a0, "A1": lambda a: run_a1(a, p1), "A2": lambda a: run_a2(a, p2), "A3": lambda a: run_a3(a, p3)}
    result = {"note": "development data only; operating parameters are the alpha=0.05 selection of artifacts/m4_policy_params.json; "
                      "dev_d1 is the selection set (optimistic), dev_d2 is exploratory", "splits": {}}
    for split in ("dev_d1", "dev_d2"):
        recs = load_dev(split)
        docs = {c: [] for c in runs}
        for rec in recs:
            a = analyze_document(rec["instance_id"], rec["text"], rec["query"], det, rel)
            for c, run in runs.items():
                docs[c].append(icr_doc(rec, run(a)))
        result["splits"][split] = {c: summarize_icr(d) for c, d in docs.items()}
        a0 = result["splits"][split]["A0"]
        assert a0["C"]["icr_micro"] == 1.0 and a0["CB"]["icr_micro"] == 1.0, "A0 must retain every core character"
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(result, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
