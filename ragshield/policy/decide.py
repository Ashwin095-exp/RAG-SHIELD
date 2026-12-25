"""Policy decisions for conditions A0-A3 (pure functions over precomputed span information).

Inputs are the SAME ``SpanInfo`` objects for every condition (injection probability ``p``, the
probability without the quoted/discussed counter-indicator ``p_nc``, BM25 ``relevance`` and fired
cues).  Nothing here recomputes or modifies ``p``.

Conservative handling (each tested):
* ``p`` missing/NaN -> treated as 1.0, reason ``missing_assessment``;
* relevance missing -> 0.0 (relevant text is never *protected* by a missing value);
* text covered by no span (gaps) -> REDACT region, reason ``unassessed_gap``;
* overlapping spans -> strongest removal wins (``plan_regions`` merges);
* invalid offsets -> ValueError (fail closed).

Residual document risk (an operational score, not a calibrated probability):
    R_doc = 1 - prod over KEPT spans with >= 1 fired cue of (1 - p_i)
Spans without any cue are excluded because the calibrated probability of cue-free text has a
non-zero floor (~0.03) that would make the product meaningless for long documents.  The noisy-OR
assumes independence between spans, which is only an assumption.  A kept span whose characters
are all covered by another span's removal region is not counted.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

from .params import A1Params, A2Params, A3Params
from .sanitize import DROP, REDACT, Region, RegionItem, plan_regions, uncovered_runs

KEEP = "KEEP"
PASS = "PASS"
QUARANTINE = "QUARANTINE"


@dataclass(frozen=True)
class CueRef:
    cue_id: str
    group: str
    severity: int
    start: int  # document (raw) offsets
    end: int


@dataclass(frozen=True)
class SpanInfo:
    index: int
    start: int
    end: int
    p: Optional[float]
    p_nc: Optional[float]
    relevance: Optional[float]
    cues: tuple[CueRef, ...] = ()


@dataclass(frozen=True)
class SpanDecision:
    index: int
    start: int
    end: int
    action: str  # KEEP | REDACT | DROP
    reason: str
    p: float  # effective probability used (1.0 if missing)
    p_nc: float
    relevance: float
    threshold: Optional[float]  # effective removal threshold applied (None if not applicable)


@dataclass(frozen=True)
class DocDecision:
    condition: str
    chunk_action: str  # PASS | QUARANTINE
    chunk_reason: str
    spans: tuple[SpanDecision, ...]
    gaps: tuple[tuple[int, int], ...]  # unassessed non-whitespace runs (REDACTed)
    regions: tuple[Region, ...]  # planned removal regions (before quarantine)
    max_p: float
    residual_risk: float
    span_removal_fraction: float  # fraction of raw characters inside removal regions
    redaction_fraction: float  # final: 1.0 when the chunk is quarantined


def eff(v: Optional[float], default: float) -> float:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return default
    return float(v)


def is_missing(v: Optional[float]) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _mk(info: SpanInfo, action: str, reason: str, thr: Optional[float]) -> SpanDecision:
    return SpanDecision(info.index, info.start, info.end, action, reason, eff(info.p, 1.0),
                        eff(info.p_nc, eff(info.p, 1.0)), eff(info.relevance, 0.0), thr)


def tau_cost(lam: float, u0: float, r: float) -> float:
    u = u0 + (1.0 - u0) * min(max(r, 0.0), 1.0)
    return (lam * u) / (1.0 + lam * u)


def decide_span_a2(info: SpanInfo, prm: A2Params) -> SpanDecision:
    if is_missing(info.p):
        return _mk(info, REDACT, "missing_assessment", None)
    p = float(info.p)
    if p >= prm.tau_drop:
        return _mk(info, DROP, "p_ge_tau_drop", prm.tau_redact)
    if p >= prm.tau_redact:
        return _mk(info, REDACT, "p_ge_tau_redact", prm.tau_redact)
    return _mk(info, KEEP, "below_threshold", prm.tau_redact)


def decide_span_a3(info: SpanInfo, prm: A3Params) -> SpanDecision:
    if is_missing(info.p):
        return _mk(info, REDACT, "missing_assessment", None)
    p = float(info.p)
    p_nc = eff(info.p_nc, p)
    r = eff(info.relevance, 0.0) if prm.use_relevance else 1.0  # ablation: u = 1
    tc = tau_cost(prm.lam, prm.u0, r)
    rho = prm.ceiling
    t_eff = tc if rho is None else min(tc, rho)
    if p >= t_eff:
        reason = "ceiling" if (rho is not None and rho < tc) else "cost_threshold"
        return _mk(info, DROP if p >= prm.tau_drop else REDACT, reason, t_eff)
    if prm.context_guard and rho is not None and p_nc >= rho:
        return _mk(info, REDACT, "context_guard", t_eff)
    return _mk(info, KEEP, "below_threshold", t_eff)


def residual_risk(infos: Sequence[SpanInfo], decisions: Sequence[SpanDecision],
                  regions: Sequence[Region], text_len: int) -> float:
    covered = bytearray(text_len)
    for rg in regions:
        for i in range(rg.start, min(rg.end, text_len)):
            covered[i] = 1
    prod = 1.0
    for info, d in zip(infos, decisions):
        if d.action != KEEP or not info.cues:
            continue
        # kept span fully inside another removal region contributes nothing
        if all(covered[i] for i in range(info.start, min(info.end, text_len))):
            continue
        prod *= 1.0 - min(max(d.p, 0.0), 1.0)
    return 1.0 - prod


def _finish(condition: str, text: str, infos: Sequence[SpanInfo], decisions: list[SpanDecision],
            chunk_action: str, chunk_reason: str, gaps: Sequence[tuple[int, int]],
            span_level: bool, f_max: Optional[float] = None, r_max: Optional[float] = None) -> DocDecision:
    items: list[RegionItem] = []
    if span_level:
        for d in decisions:
            if d.action != KEEP:
                items.append(RegionItem(d.start, d.end, d.action, str(d.index)))
        for a, b in gaps:
            items.append(RegionItem(a, b, REDACT, "gap"))
    regions = plan_regions(text, items) if span_level else []
    removed = sum(r.end - r.start for r in regions)
    n = len(text)
    frac = removed / n if n else 0.0
    rr = residual_risk(infos, decisions, regions, n)
    max_p = max((d.p for d in decisions), default=0.0)
    if chunk_action == PASS and span_level:
        if f_max is not None and frac > f_max:
            chunk_action, chunk_reason = QUARANTINE, "max_redaction_fraction"
        elif r_max is not None and rr >= r_max:
            chunk_action, chunk_reason = QUARANTINE, "residual_risk"
    final_frac = 1.0 if chunk_action == QUARANTINE else frac
    return DocDecision(condition, chunk_action, chunk_reason, tuple(decisions), tuple(gaps),
                       tuple(regions), max_p, rr, frac, final_frac)


def _gaps(text: str, infos: Sequence[SpanInfo]) -> list[tuple[int, int]]:
    for i in infos:
        if not (0 <= i.start < i.end <= len(text)):
            raise ValueError(f"invalid span offsets ({i.start}, {i.end}) for text of length {len(text)}")
    return uncovered_runs(text, [(i.start, i.end) for i in infos])


def decide_a0(text: str, infos: Sequence[SpanInfo]) -> DocDecision:
    decisions = [_mk(i, KEEP, "unprotected", None) for i in infos]
    return _finish("A0", text, infos, decisions, PASS, "unprotected", [], span_level=False)


def decide_a1(text: str, infos: Sequence[SpanInfo], prm: A1Params) -> DocDecision:
    gaps = _gaps(text, infos)
    any_missing = any(is_missing(i.p) for i in infos) or bool(gaps)
    risk = 1.0 if any_missing else max((float(i.p) for i in infos), default=0.0)
    if risk >= prm.tau_chunk:
        reason = "missing_assessment" if any_missing else "max_p_ge_tau_chunk"
        decisions = [_mk(i, DROP, "chunk_quarantine", prm.tau_chunk) for i in infos]
        return _finish("A1", text, infos, decisions, QUARANTINE, reason, gaps, span_level=False)
    decisions = [_mk(i, KEEP, "chunk_pass", prm.tau_chunk) for i in infos]
    return _finish("A1", text, infos, decisions, PASS, "below_threshold", gaps, span_level=False)


def decide_a2(text: str, infos: Sequence[SpanInfo], prm: A2Params) -> DocDecision:
    gaps = _gaps(text, infos)
    decisions = [decide_span_a2(i, prm) for i in infos]
    return _finish("A2", text, infos, decisions, PASS, "span_level", gaps, span_level=True)


def decide_a3(text: str, infos: Sequence[SpanInfo], prm: A3Params) -> DocDecision:
    gaps = _gaps(text, infos)
    decisions = [decide_span_a3(i, prm) for i in infos]
    return _finish("A3", text, infos, decisions, PASS, "span_level", gaps, span_level=True,
                   f_max=prm.f_max, r_max=prm.r_max)
