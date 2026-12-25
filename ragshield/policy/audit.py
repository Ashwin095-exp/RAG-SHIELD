"""Deterministic JSONL audit trail.

Guarantees: identical inputs + configuration -> byte-identical output (canonical JSON: sorted
keys, compact separators, floats rounded to 6 d.p.; no timestamps, paths, host names, or random
ids).  No raw document, span or query text is stored: only offsets, probabilities, cue ids and
SHA-256 digests.  (Digests of short low-entropy strings can be inverted by dictionary search, so
they are an integrity aid, not a confidentiality mechanism.)

Record types: ``run_header`` (once), then per document and condition one ``span`` record per
span followed by one ``doc`` record.

Hash definitions (UTF-8 SHA-256):
  span_sha256       the span's original text
  retained_sha256   the span's text after removal: characters of the span inside removal regions
                    are deleted; markers are not included; "" for a quarantined chunk
  original_sha256   the whole original document;  sanitized_sha256  the whole sanitized output
"""

from __future__ import annotations

from typing import Iterable, Optional

from .analysis import DocAnalysis
from .conditions import ConditionResult
from .decide import QUARANTINE
from .params import canonical_json, sha256_text

AUDIT_VERSION = "ragshield-audit-1"

REASON_TEXT = {
    "unprotected": "Condition A0 applies no protection.",
    "chunk_pass": "Chunk risk below the chunk threshold; chunk passed unchanged.",
    "chunk_quarantine": "Chunk risk at or above the chunk threshold; whole chunk removed.",
    "below_threshold": "Span probability below the removal threshold; kept.",
    "p_ge_tau_redact": "Span probability at or above the redaction threshold; redacted.",
    "p_ge_tau_drop": "Span probability at or above the drop threshold; dropped.",
    "cost_threshold": "Injection odds exceed the relevance-weighted cost threshold; removed.",
    "ceiling": "Span probability at or above the hard injection-risk ceiling; removed regardless of relevance.",
    "context_guard": "Probability without the quoted/discussed counter-indicator reached the ceiling; removed.",
    "missing_assessment": "No valid probability for this span; treated as maximal risk and removed.",
}
CHUNK_REASON_TEXT = {
    "unprotected": "Condition A0 applies no protection.",
    "below_threshold": "Chunk passed.",
    "span_level": "Span-level policy applied.",
    "max_p_ge_tau_chunk": "Maximum span probability reached the chunk threshold.",
    "missing_assessment": "A span had no valid probability or part of the text was unassessed.",
    "max_redaction_fraction": "Redacted fraction exceeded the maximum permitted; whole chunk removed.",
    "residual_risk": "Residual risk of kept spans reached the limit; whole chunk removed.",
}


def run_header(conditions: dict[str, dict], detector_sha256: str, marker: str,
               dataset_manifest_sha256: Optional[str] = None, extra: Optional[dict] = None) -> dict:
    return {"type": "run_header", "audit_version": AUDIT_VERSION, "hash": "sha256",
            "marker": marker, "conditions": conditions, "detector_sha256": detector_sha256,
            "dataset_manifest_sha256": dataset_manifest_sha256, "extra": extra or {}}


def records_for(analysis: DocAnalysis, res: ConditionResult) -> list[dict]:
    text, dec = analysis.text, res.decision
    n = len(text)
    covered = bytearray(n)
    for rg in dec.regions:
        for i in range(rg.start, rg.end):
            covered[i] = 1
    quarantined = dec.chunk_action == QUARANTINE
    by_index = {i.index: i for i in analysis.spans}
    out: list[dict] = []
    for d in dec.spans:
        info = by_index[d.index]
        retained = "" if quarantined else "".join(text[i] for i in range(d.start, d.end) if not covered[i])
        out.append({
            "type": "span", "condition": res.condition, "doc_id": analysis.doc_id,
            "span_index": d.index, "start": d.start, "end": d.end,
            "p_inj": d.p, "p_inj_without_counter_indicator": d.p_nc, "relevance": d.relevance,
            "cues": [{"cue_id": c.cue_id, "group": c.group, "severity": c.severity,
                      "start": c.start, "end": c.end} for c in info.cues],
            "action": d.action, "reason": d.reason, "reason_text": REASON_TEXT.get(d.reason, d.reason),
            "threshold": d.threshold, "policy_id": res.policy_id,
            "span_sha256": sha256_text(text[d.start:d.end]), "retained_sha256": sha256_text(retained),
        })
    out.append({
        "type": "doc", "condition": res.condition, "doc_id": analysis.doc_id,
        "chunk_action": dec.chunk_action, "chunk_reason": dec.chunk_reason,
        "chunk_reason_text": CHUNK_REASON_TEXT.get(dec.chunk_reason, dec.chunk_reason),
        "max_p": dec.max_p, "residual_risk": dec.residual_risk,
        "span_removal_fraction": dec.span_removal_fraction, "redaction_fraction": dec.redaction_fraction,
        "n_spans": len(dec.spans), "n_nonkeep_spans": sum(1 for d in dec.spans if d.action != "KEEP"),
        "regions": [{"start": r.start, "end": r.end, "action": r.action, "keys": list(r.keys)} for r in dec.regions],
        "gaps": [list(g) for g in dec.gaps],
        "original_sha256": sha256_text(text), "sanitized_sha256": sha256_text(res.sanitized_text),
        "query_sha256": sha256_text(analysis.query), "policy_id": res.policy_id,
    })
    return out


def to_jsonl(records: Iterable[dict]) -> str:
    return "".join(canonical_json(r) + "\n" for r in records)


def write_jsonl(path, records: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(to_jsonl(records))
