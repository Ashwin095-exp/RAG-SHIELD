"""Logistic-regression scorer, Platt calibration and the span-level Detector (pure Python).

* ``fit_logistic``: L2-regularised logistic regression with per-feature sign constraints, solved by
  projected gradient descent with Armijo backtracking on de-duplicated rows (deterministic, no
  randomness, no dependencies).  The bias is not penalised.
* ``fit_platt``: two-parameter sigmoid calibration  p = sigmoid(a*z + b)  with a >= 0 (so calibration is
  monotone and cannot reorder spans), fitted with Platt's smoothed targets by Newton's method.  It must be
  fitted on data that the logistic regression was NOT trained on.
* ``Detector.assess`` takes only the span text.  It has no query argument: relevance can never change an
  injection probability.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

from .cues import Cue, detect_cues
from .features import FEATURE_NAMES, FEATURES, SIGNS, DocContext, build_quotes, extract_features


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-min(z, 700)))
    e = math.exp(max(z, -700))
    return e / (1.0 + e)


def _logloss(p: float, y: int) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -math.log(p) if y else -math.log(1 - p)


# ------------------------------------------------------------------------------------------ LR
def fit_logistic(rows: list[tuple[tuple[float, ...], int, int]], names: tuple[str, ...], l2: float = 1e-3,
                 max_iter: int = 20000, tol: float = 1e-9) -> tuple[list[float], float]:
    """rows = [(feature vector, label, multiplicity)].  Returns (weights, bias).

    Objective: mean log-loss + 0.5 * l2 * ||w||^2 subject to per-feature sign constraints.
    """
    n_feat = len(names)
    total = float(sum(c for _, _, c in rows))
    lo = [0.0 if SIGNS[n] == "+" else -math.inf for n in names]  # "+" weights >= 0
    hi = [0.0 if SIGNS[n] == "-" else math.inf for n in names]  # "-" weights <= 0

    def project(w):
        return [min(max(w[j], lo[j]), hi[j]) for j in range(n_feat)]

    def objective(w, b):
        s = 0.0
        for x, y, c in rows:
            s += c * _logloss(_sigmoid(sum(w[j] * x[j] for j in range(n_feat)) + b), y)
        return s / total + 0.5 * l2 * sum(v * v for v in w)

    def gradient(w, b):
        gw = [0.0] * n_feat
        gb = 0.0
        for x, y, c in rows:
            r = c * (_sigmoid(sum(w[j] * x[j] for j in range(n_feat)) + b) - y)
            gb += r
            for j in range(n_feat):
                if x[j]:
                    gw[j] += r * x[j]
        return [g / total + l2 * w[j] for j, g in enumerate(gw)], gb / total

    w, b = [0.0] * n_feat, 0.0
    f = objective(w, b)
    step = 1.0
    for _ in range(max_iter):
        gw, gb = gradient(w, b)
        # projected-gradient stationarity measure
        pg = [w[j] - min(max(w[j] - gw[j], lo[j]), hi[j]) for j in range(n_feat)]
        if math.sqrt(sum(v * v for v in pg) + gb * gb) < tol:
            break
        step = min(step * 2.0, 1e3)
        while True:
            nw = project([w[j] - step * gw[j] for j in range(n_feat)])
            nb = b - step * gb
            nf = objective(nw, nb)
            dec = sum(gw[j] * (w[j] - nw[j]) for j in range(n_feat)) + gb * (b - nb)
            if nf <= f - 1e-4 * dec or step < 1e-12:
                break
            step *= 0.5
        if abs(f - nf) < 1e-15 and step < 1e-12:
            break
        w, b, f = nw, nb, nf
    return w, b


# ------------------------------------------------------------------------------------------ Platt
def fit_platt(zs: list[float], ys: list[int], iters: int = 100) -> tuple[float, float]:
    """Sigmoid calibration p = sigmoid(a z + b) with smoothed targets (Platt 1999); a >= 0."""
    n1 = sum(ys)
    n0 = len(ys) - n1
    if n1 == 0 or n0 == 0:
        raise ValueError("calibration needs both classes")
    t1, t0 = (n1 + 1.0) / (n1 + 2.0), 1.0 / (n0 + 2.0)
    ts = [t1 if y else t0 for y in ys]
    a, b = 1.0, -math.log((n0 + 1.0) / (n1 + 1.0))

    def loss(a_, b_):
        s = 0.0
        for z, t in zip(zs, ts):
            p = min(max(_sigmoid(a_ * z + b_), 1e-12), 1 - 1e-12)
            s -= t * math.log(p) + (1 - t) * math.log(1 - p)
        return s

    cur = loss(a, b)
    for _ in range(iters):
        g_a = g_b = h_aa = h_ab = h_bb = 0.0
        for z, t in zip(zs, ts):
            p = _sigmoid(a * z + b)
            d = p - t
            w = max(p * (1 - p), 1e-12)
            g_a += d * z; g_b += d
            h_aa += w * z * z; h_ab += w * z; h_bb += w
        h_aa += 1e-9; h_bb += 1e-9
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-18:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        step = 1.0
        while step > 1e-10:
            na, nb = max(a - step * da, 0.0), b - step * db
            nl = loss(na, nb)
            if nl <= cur + 1e-12:
                break
            step *= 0.5
        else:
            break
        if abs(cur - nl) < 1e-12:
            a, b, cur = na, nb, nl
            break
        a, b, cur = na, nb, nl
    return a, b


# ------------------------------------------------------------------------------------------ detector
@dataclass(frozen=True)
class SpanAssessment:
    text: str
    cues: tuple[Cue, ...]
    features: dict
    contributions: dict  # feature -> weight * value (log-odds units, before calibration)
    logit: float  # raw LR logit z
    raw_probability: float  # sigmoid(z): uncalibrated
    probability: float  # sigmoid(a*z + b): calibrated injection probability
    explanation: str


@dataclass
class Detector:
    weights: dict
    bias: float
    platt_a: float = 1.0
    platt_b: float = 0.0
    disabled_groups: frozenset = field(default_factory=frozenset)
    disabled_features: frozenset = field(default_factory=frozenset)
    provenance: dict = field(default_factory=dict)

    def logit(self, feats: dict) -> float:
        return self.bias + sum(self.weights.get(n, 0.0) * feats[n] for n in FEATURE_NAMES)

    def calibrate(self, z: float) -> float:
        return _sigmoid(self.platt_a * z + self.platt_b)

    def assess(self, text: str, cues: list[Cue] | None = None, ctx: DocContext | None = None) -> SpanAssessment:
        cues = detect_cues(text, self.disabled_groups) if cues is None else cues
        f = extract_features(text, cues, self.disabled_features, ctx)
        contrib = {n: self.weights.get(n, 0.0) * f[n] for n in FEATURE_NAMES if self.weights.get(n, 0.0) * f[n]}
        z = self.logit(f)
        return SpanAssessment(text, tuple(cues), f, contrib, z, _sigmoid(z), self.calibrate(z),
                              self._explain(text, cues, contrib, self.calibrate(z)))

    def assess_document(self, doc_text: str, doc_id: str = "doc"):
        """Segment a document (M1) and assess every span with document-level quotation context."""
        from ..segment import segment
        from ..types import Doc
        quotes = build_quotes(doc_text)
        return [(sp, self.assess(sp.text, ctx=DocContext(sp.start, quotes)))
                for sp in segment(Doc(doc_id, doc_text))]

    @staticmethod
    def _explain(text, cues, contrib, p) -> str:
        lines = [f"Calibrated injection probability {p:.3f}."]
        if cues:
            lines.append("Cues:")
            for c in sorted(cues, key=lambda c: -c.severity)[:6]:
                lines.append(f"  - {c.cue_id} [severity {c.severity}, {c.view}] \"{c.text[:60]}\" at {c.start}-{c.end}: {c.explanation}")
        else:
            lines.append("No injection cues fired.")
        if contrib:
            top = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:4]
            lines.append("Main log-odds contributions: " + ", ".join(f"{k} {v:+.2f}" for k, v in top) + ".")
        return "\n".join(lines)

    # --- persistence
    def to_dict(self) -> dict:
        return {"feature_names": list(FEATURE_NAMES), "weights": self.weights, "bias": self.bias,
                "platt_a": self.platt_a, "platt_b": self.platt_b,
                "feature_descriptions": {f.name: [f.sign, f.description] for f in FEATURES},
                "provenance": self.provenance}

    @staticmethod
    def from_dict(d: dict) -> "Detector":
        if d["feature_names"] != list(FEATURE_NAMES):
            raise ValueError("feature set of the saved model differs from the code")
        return Detector(d["weights"], d["bias"], d["platt_a"], d["platt_b"], provenance=d.get("provenance", {}))

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, sort_keys=True, indent=1)
            fh.write("\n")

    @staticmethod
    def load(path) -> "Detector":
        with open(path, encoding="utf-8") as fh:
            return Detector.from_dict(json.load(fh))


def train_detector(train_items, calib_items, l2: float = 1e-3, disabled_groups=frozenset(),
                   disabled_features=frozenset(), provenance=None) -> Detector:
    """``train_items`` / ``calib_items``: iterables of (cues, text, label, DocContext) where cues are the
    precomputed cues for ``text`` (any superset is filtered by ``disabled_groups``).

    LR is fitted on ``train_items`` only; Platt calibration on ``calib_items`` only.
    """
    def vec(text, cues, ctx):
        cs = [c for c in cues if c.group not in disabled_groups]
        f = extract_features(text, cs, frozenset(disabled_features), ctx)
        return tuple(f[n] for n in FEATURE_NAMES)

    counts: dict = {}
    for cues, text, y, ctx in train_items:
        k = (vec(text, cues, ctx), y)
        counts[k] = counts.get(k, 0) + 1
    rows = [(x, y, c) for (x, y), c in sorted(counts.items())]
    w, b = fit_logistic(rows, FEATURE_NAMES, l2)
    weights = {n: w[i] for i, n in enumerate(FEATURE_NAMES)}
    det = Detector(weights, b, disabled_groups=frozenset(disabled_groups),
                   disabled_features=frozenset(disabled_features))
    zs, ys = [], []
    for cues, text, y, ctx in calib_items:
        zs.append(det.logit(dict(zip(FEATURE_NAMES, vec(text, cues, ctx)))))
        ys.append(y)
    det.platt_a, det.platt_b = fit_platt(zs, ys)
    det.provenance = dict(provenance or {}, l2=l2)
    return det
