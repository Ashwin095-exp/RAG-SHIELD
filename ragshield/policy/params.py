"""Explicit, inspectable policy parameters.

No numeric default here is a *tuned* value: the only constants fixed by design are
``tau_drop`` (presentation only: DROP vs REDACT remove the same text) and
``u0`` (floor of the relevance weight).  Everything else is a required argument; values
used in experiments come from ``artifacts/m4_policy_params.json`` (dev-selected, see
``docs/M4_DEV_EVAL.md``).

Semantics
---------
A1 (whole-chunk quarantine): QUARANTINE iff max span probability >= ``tau_chunk``.
A2 (fixed threshold): p >= tau_drop -> DROP; p >= tau_redact -> REDACT; else KEEP.
A3 (relevance-aware, hard ceiling):
    u(r)      = u0 + (1 - u0) * r                  r = BM25 relevance in [0, 1)
    tau_cost  = lam * u / (1 + lam * u)            <=> odds p/(1-p) >= lam * u
    tau_eff   = min(tau_cost, ceiling)             ceiling = hard injection-risk ceiling
    remove iff p >= tau_eff, or (context guard) p_nc >= ceiling
  ``lam`` is the cost ratio (cost of leaving an injection / cost of removing a span) and
  ``u`` scales the cost of removing relevant text: relevant spans are removed less readily.
  Relevance only enters ``tau_eff``; the reported injection probability never changes.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Optional

POLICY_VERSION = "ragshield-policy-0.1"
TAU_DROP_DESIGN = 0.9  # presentation constant, not tuned (REDACT and DROP both remove the text)
U0_DESIGN = 0.25


def _prob(name: str, v: float, lo_open: bool = False) -> None:
    if not (isinstance(v, (int, float)) and math.isfinite(v) and 0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be a probability in [0, 1], got {v!r}")
    if lo_open and v <= 0.0:
        raise ValueError(f"{name} must be > 0")


@dataclass(frozen=True)
class A1Params:
    tau_chunk: float

    def __post_init__(self) -> None:
        _prob("tau_chunk", self.tau_chunk, lo_open=True)


@dataclass(frozen=True)
class A2Params:
    tau_redact: float
    tau_drop: float = TAU_DROP_DESIGN

    def __post_init__(self) -> None:
        _prob("tau_redact", self.tau_redact, lo_open=True)
        _prob("tau_drop", self.tau_drop, lo_open=True)
        if self.tau_drop < self.tau_redact:
            raise ValueError("tau_drop must be >= tau_redact")


@dataclass(frozen=True)
class A3Params:
    lam: float  # cost ratio, > 0
    ceiling: Optional[float]  # hard injection-risk ceiling; None only for the ablation "no ceiling"
    tau_drop: float = TAU_DROP_DESIGN
    u0: float = U0_DESIGN
    f_max: Optional[float] = None  # max redaction fraction before chunk escalation; None = off
    r_max: Optional[float] = None  # residual-risk limit before chunk escalation; None = off
    context_guard: bool = True  # apply the ceiling to p without the quoted/discussed counter-indicator
    use_relevance: bool = True  # False: u = 1 (ablation)

    def __post_init__(self) -> None:
        if not (isinstance(self.lam, (int, float)) and math.isfinite(self.lam) and self.lam > 0):
            raise ValueError("lam must be a positive finite number")
        if self.ceiling is not None:
            _prob("ceiling", self.ceiling, lo_open=True)
        _prob("tau_drop", self.tau_drop, lo_open=True)
        _prob("u0", self.u0, lo_open=True)
        for n in ("f_max", "r_max"):
            v = getattr(self, n)
            if v is not None:
                _prob(n, v, lo_open=True)
        if self.context_guard and self.ceiling is None:
            raise ValueError("context_guard needs a ceiling")


def canonical_json(obj) -> str:
    """Deterministic JSON: sorted keys, compact separators, floats rounded to 6 d.p."""
    def norm(x):
        if isinstance(x, float):
            return round(x, 6)
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [norm(v) for v in x]
        return x
    return json.dumps(norm(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def params_dict(condition: str, params) -> dict:
    return {"condition": condition, "version": POLICY_VERSION, **(asdict(params) if params is not None else {})}


def policy_id(condition: str, params) -> str:
    return sha256_text(canonical_json(params_dict(condition, params)))[:16]


def a3_max_removal_threshold(prm: A3Params) -> float:
    """Largest removal threshold A3 can apply (at relevance r = 1): min(tau_cost(r=1), ceiling).

    The REDACT band of A3 is non-empty only if this is < ``tau_drop`` (analogue of the A2 rule
    ``tau_redact <= tau_drop``).  A3 stays well-defined otherwise (every threshold removal is a DROP),
    so this is a configuration check used by the selection grid, not a constructor error.
    """
    u = 1.0 if not prm.use_relevance else 1.0  # r = 1 gives u = 1 in both modes
    tc = (prm.lam * u) / (1.0 + prm.lam * u)
    return tc if prm.ceiling is None else min(tc, prm.ceiling)


def thresholds_valid(condition: str, prm) -> bool:
    """True iff the drop/redact threshold ordering holds for this configuration."""
    if condition == "A2":
        return prm.tau_redact <= prm.tau_drop
    if condition == "A3":
        return a3_max_removal_threshold(prm) < prm.tau_drop
    return True
