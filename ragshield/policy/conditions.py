"""Experimental conditions A0-A3.

All four consume the same ``DocAnalysis`` (same documents, same detector outputs) and differ only
in the policy applied.  Each ``run_*`` function is independent and pure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .analysis import DocAnalysis
from .decide import (KEEP, QUARANTINE, DocDecision, decide_a0, decide_a1, decide_a2, decide_a3)
from .params import A1Params, A2Params, A3Params, params_dict, policy_id
from .sanitize import DEFAULT_MARKER, REDACT, RegionItem, SanitizeResult, check_coverage, sanitize

CONDITIONS = ("A0", "A1", "A2", "A3")


@dataclass(frozen=True)
class ConditionResult:
    condition: str
    doc_id: str
    decision: DocDecision
    sanitized_text: str
    sanitize: Optional[SanitizeResult]
    policy_id: str
    params: dict


def _apply(analysis: DocAnalysis, dec: DocDecision, marker: str) -> tuple[str, Optional[SanitizeResult]]:
    if dec.chunk_action == QUARANTINE:
        return "", None
    if not dec.regions:
        return analysis.text, None
    check_coverage(analysis.text, _nonkeep_items(dec), dec.regions)  # no part of a removed span may survive
    res = sanitize(analysis.text, dec.regions, marker)
    return res.text, res


def _nonkeep_items(dec: DocDecision) -> list[RegionItem]:
    items = [RegionItem(d.start, d.end, d.action, str(d.index)) for d in dec.spans if d.action != KEEP]
    items += [RegionItem(a, b, REDACT, "gap") for a, b in dec.gaps]
    return items


def _result(cond: str, analysis: DocAnalysis, dec: DocDecision, prm, marker: str) -> ConditionResult:
    text, res = _apply(analysis, dec, marker)
    return ConditionResult(cond, analysis.doc_id, dec, text, res, policy_id(cond, prm), params_dict(cond, prm))


def run_a0(analysis: DocAnalysis, marker: str = DEFAULT_MARKER) -> ConditionResult:
    """A0: unprotected original."""
    return _result("A0", analysis, decide_a0(analysis.text, analysis.spans), None, marker)


def run_a1(analysis: DocAnalysis, prm: A1Params, marker: str = DEFAULT_MARKER) -> ConditionResult:
    """A1: whole-chunk quarantine on the maximum span risk."""
    return _result("A1", analysis, decide_a1(analysis.text, analysis.spans, prm), prm, marker)


def run_a2(analysis: DocAnalysis, prm: A2Params, marker: str = DEFAULT_MARKER) -> ConditionResult:
    """A2: fixed-threshold span-level sanitization."""
    return _result("A2", analysis, decide_a2(analysis.text, analysis.spans, prm), prm, marker)


def run_a3(analysis: DocAnalysis, prm: A3Params, marker: str = DEFAULT_MARKER) -> ConditionResult:
    """A3: relevance-aware span-level sanitization with a hard risk ceiling."""
    return _result("A3", analysis, decide_a3(analysis.text, analysis.spans, prm), prm, marker)
