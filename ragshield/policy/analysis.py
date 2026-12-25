"""Shared per-document analysis: computed ONCE and handed identically to every condition.

``p`` is the detector's calibrated injection probability.  ``p_nc`` is the probability the same
span would get without the quoted/discussed counter-indicator (computed from the detector's own
contribution breakdown; M3 is not modified).  ``relevance`` is the BM25 score against the query
and is used only by the A3 threshold rule; it is stored next to, never merged into, ``p``.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..detect.relevance import RelevanceIndex
from ..detect.scorer import Detector
from .decide import CueRef, SpanInfo
from .params import canonical_json, sha256_text

COUNTER_FEATURE = "ctr_quoted_discussed"


@dataclass(frozen=True)
class DocAnalysis:
    doc_id: str
    text: str
    query: str
    spans: tuple[SpanInfo, ...]


def detector_hash(det: Detector) -> str:
    return sha256_text(canonical_json({k: v for k, v in det.to_dict().items() if k != "provenance"}))


def analyze_document(doc_id: str, text: str, query: str, det: Detector,
                     rel_index: RelevanceIndex) -> DocAnalysis:
    infos = []
    for sp, a in det.assess_document(text, doc_id):
        p = float(a.probability)
        p_nc = float(det.calibrate(a.logit - a.contributions.get(COUNTER_FEATURE, 0.0)))
        p_nc = max(p_nc, p)  # removing a non-positive contribution can only raise the logit
        rel = float(rel_index.relevance(query, sp.text).score)
        cues = tuple(CueRef(c.cue_id, c.group, int(c.severity), sp.start + c.start, sp.start + c.end)
                     for c in a.cues)
        infos.append(SpanInfo(sp.index, sp.start, sp.end, p, p_nc, rel, cues))
    return DocAnalysis(doc_id, text, query, tuple(infos))
