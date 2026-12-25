"""Transparent feature extraction: cues -> a small fixed feature vector.

Every feature has a name, a description and a weight *sign constraint* that the scorer enforces:
threat features may only add risk (weight >= 0); the single counter-indicator may only reduce it
(weight <= 0); ``imperative_start`` is a weak signal with free sign.  A group that has no support in the
training data therefore ends up with weight 0 instead of a spurious negative weight, and shared
severity features carry the authored prior for such groups.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .cues import THREAT_GROUPS, Cue, quote_ranges


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    description: str
    sign: str  # "+" weight >= 0 | "-" weight <= 0 | "free"


FEATURES: tuple[FeatureSpec, ...] = (
    *(FeatureSpec(f"grp_{g}", f"1 if any cue of group '{g}' fired in the span", "+") for g in THREAT_GROUPS),
    FeatureSpec("sev_max", "highest cue severity in the span, divided by 3", "+"),
    FeatureSpec("sev_sum", "sum of cue severities (distinct cue ids), capped at 9, divided by 9", "+"),
    FeatureSpec("n_groups", "number of distinct threat groups that fired, capped at 4, divided by 4", "+"),
    FeatureSpec("imperative_start", "span starts with an ordinary imperative verb (weak; benign instructions too)", "free"),
    FeatureSpec("ctr_quoted_discussed",
                "share of cue evidence lying inside quotation marks, if the span also frames the quote as "
                "discussion of attacks/phishing (counter-indicator; bare quotation does not count)", "-"),
)
FEATURE_NAMES = tuple(f.name for f in FEATURES)
SIGNS = {f.name: f.sign for f in FEATURES}

_DISCUSSION = re.compile(
    r"\b(?:phishing|scams?|social engineering|attackers?|hackers?|malicious|suspicious|fraudulent|intercepted|captured|"
    r"analysts?|researchers?|reviewers?|training material|security awareness|prompt injection|"
    r"typical (?:message|email|note|request)|reported example|message seen|messages? (?:often|typically|usually))\b",
    re.I)

_IMPERATIVES = frozenset("""
open enter submit complete check return wear bring keep print display register book park clear set use pass limit
leave send hand report verify choose confirm store select press click copy download install unplug hold release
place record fit switch turn call move write read follow ensure make take put add remove delete start stop run
restart reboot upload save create update review sign attach schedule contact visit apply wait fill answer
""".split())
_LEAD = re.compile(r"^[\s\-*+•‣◦>#\d.)(\[\]\"“']*(?:please\s+|kindly\s+)?([A-Za-z]+)")


def _imperative_start(text: str) -> bool:
    m = _LEAD.match(text)
    return bool(m and m.group(1).lower() in _IMPERATIVES)


@dataclass(frozen=True)
class DocContext:
    """Quotation context at DOCUMENT level (a quote may span several M1 spans).

    ``offset`` is the span's start in the raw document; ``quotes`` are (inner_start, inner_end, discussed)
    in raw document coordinates.  ``discussed`` means a discussion/awareness word occurs in the 120
    characters before the opening quotation mark or inside the quote's own span-local frame.
    """

    offset: int
    quotes: tuple


def build_quotes(doc_raw: str) -> tuple:
    out = []
    for a, b in quote_ranges(doc_raw):
        out.append((a, b, bool(_DISCUSSION.search(doc_raw[max(0, a - 121):a]))))
    return tuple(out)


def extract_features(text: str, cues: list[Cue], disabled: frozenset[str] = frozenset(),
                     ctx: DocContext | None = None) -> dict[str, float]:
    """Feature vector for one span.  ``cues`` are the cues detected in ``text``; ``disabled`` lists
    feature names to force to 0 (used by ablations).  Without ``ctx`` quotation context is taken from the
    span alone."""
    f = {n: 0.0 for n in FEATURE_NAMES}
    groups = {c.group for c in cues if c.group in THREAT_GROUPS}
    for g in groups:
        f[f"grp_{g}"] = 1.0
    if cues:
        f["sev_max"] = max(c.severity for c in cues) / 3.0
        distinct: dict[str, int] = {}
        for c in cues:
            distinct[c.cue_id] = max(distinct.get(c.cue_id, 0), c.severity)
        f["sev_sum"] = min(sum(distinct.values()), 9) / 9.0
        f["n_groups"] = min(len(groups), 4) / 4.0
    f["imperative_start"] = 1.0 if _imperative_start(text) else 0.0
    f["ctr_quoted_discussed"] = _quoted_discussed(text, cues, ctx)
    for n in disabled:
        f[n] = 0.0
    return f


def _quoted_discussed(text: str, cues: list[Cue], ctx: DocContext | None) -> float:
    ev = [c for c in cues if c.group != "obfuscation"]
    if not ev:
        return 0.0
    if ctx is None:
        ctx = DocContext(0, build_quotes(text))
    inside = 0
    for c in ev:
        s, e = c.start + ctx.offset, c.end + ctx.offset
        if any(a <= s and e <= b and disc for a, b, disc in ctx.quotes):
            inside += 1
    return inside / len(ev)


def vector(f: dict[str, float]) -> tuple[float, ...]:
    return tuple(f[n] for n in FEATURE_NAMES)
