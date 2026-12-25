"""Statistical procedures of docs/M5_EVALUATION_PROTOCOL.md section 4 (pure Python, deterministic).

Procedures (nothing else is used):

* Clopper-Pearson (CP) bounds: exact binomial, one-sided upper (``cp_upper``), lower, and two-sided
  (``cp_two_sided``).  ASSUMPTION: independent units with a common event probability.  Records here share
  templates/schemas and have heterogeneous probabilities, so no coverage or conservatism claim is made.
* Cluster bootstrap (``ClusterResampler``): whole clusters are resampled with replacement (B replicates,
  fixed seed, ``random.Random(seed).random()`` only, which is stable across Python versions); the statistic is
  the ratio estimator sum(values)/n over the resampled documents.  Percentile intervals.  Draws are generated
  once per (population, cluster key) and reused for every condition and comparison, so comparisons are paired.
  LIMITATIONS: with about 26-39 clusters the percentile bootstrap is approximate; for rare events it is
  unreliable and degenerates to zero width when no event occurs (hence it is combined with CP, never used alone);
  clusters are crossed (template x schema) and only one key is resampled at a time.
* Two-way (pigeonhole) cluster bootstrap (``TwoWayResampler``), the only resampler that addresses the crossed
  template x schema dependence; see its docstring and artifacts/m5_stats_validation.json for what it does and
  does not guarantee.
* Percentile rules.  With replicates sorted ascending r[0..B-1]: one-sided upper bound at confidence c is
  r[ceil(c*B)-1]; two-sided interval at level L=1-a is [r[floor(a/2*B)], r[ceil((1-a/2)*B)-1]].
* Hypothesis tests for a paired mean difference (amendment 0.4).  The ordinary bootstrap replicates are
  replicates of the OBSERVED difference: they are centred near the observed value, not near zero, so a
  tail count such as min(#{r<=0}, #{r>=0})/B is a confidence-interval-inversion quantity, not a p-value computed
  under the null distribution.  With few clusters it is anti-conservative (three clusters that all favour X
  give a tail count of about 1/B although the exact sign-flip p-value is 2/2^3 = 0.25).  It is kept only as the
  descriptive field ``p_boot_tailcount_template`` and is never used for a decision.
  Two procedures are provided.
  (1) ``ClusterSignFlip``: one-way cluster sign-flip randomisation test.  H0: the paired difference of a cluster
  is symmetric about zero (under the protocol's null the two conditions are interchangeable).  The statistic is
  sum_i d_i; each whole cluster's summed difference is multiplied by an independent random sign.  Exact
  enumeration of all 2^k sign vectors when k <= ``EXACT_MAX_CLUSTERS``, otherwise B Monte Carlo sign vectors,
  p = (1+#{|T*|>=|T|})/(B+1).  Valid when clusters are independent under H0 and symmetry holds; it needs no
  normality and no large cluster count.  It is NOT valid when the dependence is crossed: it only flips one
  factor, the other factor's shared effects remain (synthetic validation: rejection 0.11-0.16 at nominal 0.05 when both factors matter, 0.69-0.70 when only the other factor carries the dependence).
  (2) ``TwoWayResampler.p_null_centred``: null-centred two-way (pigeonhole) cluster bootstrap p-value,
  p = (1+#{|r*|>=|mean|})/(B+1) where r* are replicates of the mean of the centred differences (d_i - mean).
  This is the CONFIRMATORY p-value (key ``p``) whenever a two-way resampler is supplied; the one-way sign-flip
  p-values are reported as sensitivity analyses.  Holm is applied to the confirmatory p-values.
* Exact McNemar (two-sided): with b and c discordant pairs, p = min(1, 2*P(Bin(b+c, 1/2) <= min(b,c))).
* Holm step-down adjustment of p-values (family-wise error control, no independence assumption).
* Descriptive security-target check (formerly "certification"): the PRIMARY pre-registered rule is
  UCB3 = max(CP one-sided, template-cluster bootstrap one-sided, schema-cluster bootstrap one-sided);
  ``rule3_ucb_le_alpha`` is True iff UCB3 <= alpha.  The SENSITIVITY rule UCB4 additionally includes the two-way
  bootstrap bound (``ucb_sensitivity4``, ``sensitivity4_ucb_le_alpha``).  Neither is a certificate, a proof of a
  population-level security guarantee, or a guaranteed-coverage bound: CP assumes independent units with a
  common probability, and no bound here has guaranteed 95% coverage under arbitrary crossed heterogeneity.
* Matching: paired CSR-difference 95% template-cluster bootstrap interval inside [-delta, +delta].
* Two separate outputs for the H2 family.  (i) Holm-adjusted p-values (from the sign-flip p-values above).
  (ii) Bonferroni simultaneous intervals: each of the m comparisons gets a two-sided percentile interval at
  individual level 1 - 0.05/m (98.333% for m = 3), intended to give at least 95% family-wise coverage if the
  underlying interval method is valid.  These are NOT Holm-adjusted confidence intervals.
* Cells with fewer than ``MIN_CELL`` documents get counts and point estimates only.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Optional, Sequence

from ..dataset.sizing import binom_cdf

MIN_CELL = 30
DESCRIPTIVE_NOTE = ("descriptive convention; not a certificate or proof of a population-level guarantee; "
                    "no guaranteed 95% coverage under arbitrary crossed heterogeneity")


# ---- Clopper-Pearson -----------------------------------------------------------------------------
def cp_upper(x: int, n: int, conf: float = 0.95) -> Optional[float]:
    """One-sided CP upper bound: the p with P(Bin(n,p) <= x) = 1 - conf."""
    if n <= 0 or x < 0 or x > n:
        raise ValueError("need 0 <= x <= n and n > 0")
    if x == n:
        return 1.0
    a = 1.0 - conf
    lo, hi = x / n, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if binom_cdf(x, n, mid) > a:
            lo = mid
        else:
            hi = mid
    return hi


def cp_lower(x: int, n: int, conf: float = 0.95) -> Optional[float]:
    """One-sided CP lower bound: the p with P(Bin(n,p) >= x) = 1 - conf."""
    if n <= 0 or x < 0 or x > n:
        raise ValueError("need 0 <= x <= n and n > 0")
    if x == 0:
        return 0.0
    a = 1.0 - conf
    lo, hi = 0.0, x / n
    for _ in range(100):
        mid = (lo + hi) / 2
        if 1.0 - binom_cdf(x - 1, n, mid) < a:
            lo = mid
        else:
            hi = mid
    return lo


def cp_two_sided(x: int, n: int, level: float = 0.95) -> tuple[float, float]:
    c = 1.0 - (1.0 - level) / 2.0
    return cp_lower(x, n, c), cp_upper(x, n, c)


# ---- cluster bootstrap ---------------------------------------------------------------------------
def derive_seed(base: int, label: str) -> int:
    return int(hashlib.sha256(f"{base}|{label}".encode("utf-8")).hexdigest()[:12], 16)


class ClusterResampler:
    def __init__(self, keys: Sequence[str], b: int, seed: int):
        if len(keys) == 0:
            raise ValueError("cannot resample an empty population")
        if b < 1:
            raise ValueError("need at least one bootstrap replicate")
        groups: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            groups.setdefault(str(k), []).append(i)
        self.names = sorted(groups)
        self.members = [groups[k] for k in self.names]
        self.n, self.k, self.b, self.seed = len(keys), len(self.names), b, seed
        rng = random.Random(seed)
        self.draws = [[int(rng.random() * self.k) for _ in range(self.k)] for _ in range(b)]

    def replicate_means(self, values: Sequence[float]) -> list[float]:
        if len(values) != self.n:
            raise ValueError("values must align with the resampler's documents")
        sums = [sum(values[i] for i in m) for m in self.members]
        cnts = [len(m) for m in self.members]
        out = []
        for d in self.draws:
            out.append(sum(sums[j] for j in d) / sum(cnts[j] for j in d))
        return out


class TwoWayResampler:
    """Two-way (pigeonhole) cluster bootstrap for crossed template x schema dependence.

    Templates and schemas are resampled INDEPENDENTLY with replacement; a document receives weight
    (times its template was drawn) x (times its schema was drawn); the statistic is sum(w*v)/sum(w).
    Draws are generated once and reused for every series (paired across conditions).  A replicate whose selected
    template x schema combinations contain no document (zero total weight) is skipped and counted in
    ``n_skipped``; percentiles use the retained replicates.
    Known properties (Owen 2007, and this project's synthetic validation): it is approximately calibrated when
    both sources of dependence are present and CONSERVATIVE (variance overstated, up to about 3x here) when
    there is little cluster dependence; it needs reasonably many clusters on both factors (26-39 here is
    workable but not generous).
    """

    def __init__(self, tkeys: Sequence[str], skeys: Sequence[str], b: int, seed: int):
        if len(tkeys) != len(skeys):
            raise ValueError("template and schema keys must align")
        if len(tkeys) == 0:
            raise ValueError("cannot resample an empty population")
        if b < 1:
            raise ValueError("need at least one bootstrap replicate")
        self.tnames, self.snames = sorted(set(map(str, tkeys))), sorted(set(map(str, skeys)))
        ti = {k: i for i, k in enumerate(self.tnames)}
        si = {k: i for i, k in enumerate(self.snames)}
        cells: dict[tuple[int, int], list[int]] = {}
        for i, (a, c) in enumerate(zip(tkeys, skeys)):
            cells.setdefault((ti[str(a)], si[str(c)]), []).append(i)
        self.cell_keys = sorted(cells)
        self.cell_members = [cells[k] for k in self.cell_keys]
        self.n, self.kt, self.ks, self.b, self.seed = len(tkeys), len(self.tnames), len(self.snames), b, seed
        rng = random.Random(seed)
        self.wt, self.ws = [], []
        for _ in range(b):
            wt, ws = [0] * self.kt, [0] * self.ks
            for _ in range(self.kt):
                wt[int(rng.random() * self.kt)] += 1
            for _ in range(self.ks):
                ws[int(rng.random() * self.ks)] += 1
            self.wt.append(wt)
            self.ws.append(ws)
        counts = [len(m) for m in self.cell_members]
        self._den = []
        for wt, ws in zip(self.wt, self.ws):
            self._den.append(sum(wt[a] * ws[c] * k for (a, c), k in zip(self.cell_keys, counts)))
        self.n_skipped = sum(1 for d in self._den if d == 0)

    def replicate_means(self, values: Sequence[float]) -> list[float]:
        if len(values) != self.n:
            raise ValueError("values must align with the resampler's documents")
        sums = [sum(values[i] for i in m) for m in self.cell_members]
        out = []
        for wt, ws, den in zip(self.wt, self.ws, self._den):
            if den == 0:
                continue
            out.append(sum(wt[a] * ws[c] * v for (a, c), v in zip(self.cell_keys, sums)) / den)
        return out

    def p_null_centred(self, values: Sequence[float]) -> float:
        """Null-centred bootstrap p-value of mean = 0: replicates of the mean of (v - mean) compared with |mean|."""
        mean = sum(values) / len(values)
        reps = self.replicate_means([v - mean for v in values])
        t = abs(mean)
        tol = 1e-12 * max(1.0, t)
        return (1 + sum(1 for r in reps if abs(r) >= t - tol)) / (len(reps) + 1)


def q_upper(reps: Sequence[float], conf: float = 0.95) -> float:
    s = sorted(reps)
    return s[min(len(s) - 1, max(0, math.ceil(conf * len(s)) - 1))]


def q_interval(reps: Sequence[float], level: float = 0.95) -> tuple[float, float]:
    s = sorted(reps)
    a, b = 1.0 - level, len(s)
    return s[max(0, math.floor(a / 2 * b))], s[min(b - 1, math.ceil((1 - a / 2) * b) - 1)]


def boot_tailcount_two_sided(reps: Sequence[float]) -> float:
    """DESCRIPTIVE ONLY: CI-inversion tail count of ordinary bootstrap replicates (see module docstring).

    Not a null-distribution p-value; never used for a decision."""
    b = len(reps)
    le = sum(1 for r in reps if r <= 0)
    ge = sum(1 for r in reps if r >= 0)
    return min(1.0, 2.0 * min((1 + le) / (b + 1), (1 + ge) / (b + 1)))


EXACT_MAX_CLUSTERS = 16


class ClusterSignFlip:
    """Cluster-level sign-flip randomisation test for H0: paired differences symmetric about zero.

    Sign vectors are generated once per (population, cluster key) and reused for every comparison.
    """

    def __init__(self, keys: Sequence[str], b: int, seed: int):
        if len(keys) == 0:
            raise ValueError("cannot test an empty population")
        if b < 1:
            raise ValueError("need at least one randomisation draw")
        groups: dict[str, list[int]] = {}
        for i, k in enumerate(keys):
            groups.setdefault(str(k), []).append(i)
        self.names = sorted(groups)
        self.members = [groups[k] for k in self.names]
        self.n, self.k, self.b, self.seed = len(keys), len(self.names), b, seed
        self.exact = self.k <= EXACT_MAX_CLUSTERS
        if self.exact:
            self.signs = [[1 if (mask >> j) & 1 else -1 for j in range(self.k)] for mask in range(2 ** self.k)]
        else:
            rng = random.Random(seed)
            self.signs = [[1 if rng.random() < 0.5 else -1 for _ in range(self.k)] for _ in range(b)]

    @property
    def p_min(self) -> float:
        return 2.0 / (2 ** self.k) if self.exact else 1.0 / (self.b + 1)

    def p_value(self, values: Sequence[float]) -> float:
        if len(values) != self.n:
            raise ValueError("values must align with the test's documents")
        sums = [sum(values[i] for i in m) for m in self.members]
        t = abs(sum(sums))
        tol = 1e-12 * max(1.0, sum(abs(x) for x in sums))
        hits = sum(1 for sg in self.signs if abs(sum(e * x for e, x in zip(sg, sums))) >= t - tol)
        if self.exact:
            return hits / len(self.signs)
        return (1 + hits) / (self.b + 1)


# ---- exact tests and multiplicity ----------------------------------------------------------------
def mcnemar_exact(b: int, c: int) -> float:
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def holm(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    for p in pvals:
        if not (0.0 <= p <= 1.0):
            raise ValueError("p-values must lie in [0, 1]")
    order = sorted(range(m), key=lambda i: (pvals[i], i))
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pvals[i])
        adj[i] = min(1.0, run)
    return adj


# ---- composite procedures ------------------------------------------------------------------------
def describe_rate(values: Sequence[int], template: Optional[ClusterResampler], schema: Optional[ClusterResampler],
                  conf: float = 0.95) -> dict:
    """Rate with CP and cluster-bootstrap intervals; counts only below ``MIN_CELL`` documents."""
    n = len(values)
    x = int(sum(values))
    out: dict = {"n": n, "x": x, "rate": (x / n) if n else None}
    if n < MIN_CELL:
        out["note"] = f"fewer than {MIN_CELL} documents: counts only"
        return out
    lo, hi = cp_two_sided(x, n, conf)
    out["cp_two_sided"] = [lo, hi]
    out["cp_ucb"] = cp_upper(x, n, conf)
    ucbs = [out["cp_ucb"]]
    for name, rs in (("template", template), ("schema", schema)):
        if rs is None:
            continue
        reps = rs.replicate_means([float(v) for v in values])
        out[f"boot_{name}_two_sided"] = list(q_interval(reps, conf))
        out[f"boot_{name}_ucb"] = q_upper(reps, conf)
        out[f"boot_{name}_n_clusters"] = rs.k
        ucbs.append(out[f"boot_{name}_ucb"])
    out["ucb_max"] = max(ucbs)
    return out


def assess_target(values: Sequence[int], alpha: float, template: ClusterResampler, schema: ClusterResampler,
                  conf: float = 0.95, twoway: Optional[TwoWayResampler] = None) -> dict:
    """Descriptive check: is max(CP, template bootstrap, schema bootstrap) upper bound <= alpha?

    The primary pre-registered rule is the three-bound maximum (``ucb``, ``rule3_ucb_le_alpha``).  If ``twoway``
    is given, the two-way bootstrap bound and the four-bound maximum are ADDITIONALLY reported as a sensitivity
    result (``boot_twoway_ucb``, ``ucb_sensitivity4``, ``sensitivity4_ucb_le_alpha``); they never replace the
    primary rule.  All underlying bounds are reported separately.  Not a certificate or a coverage guarantee."""
    if len(values) == 0:
        return {"n": 0, "x": 0, "alpha": alpha, "rule3_ucb_le_alpha": False, "note": "empty population"}
    n, x = len(values), int(sum(values))
    cp = cp_upper(x, n, conf)
    bt = q_upper(template.replicate_means([float(v) for v in values]), conf)
    bs = q_upper(schema.replicate_means([float(v) for v in values]), conf)
    ucb = max(cp, bt, bs)
    out = {"n": n, "x": x, "rate": x / n, "alpha": alpha, "cp_ucb": cp, "boot_template_ucb": bt,
           "boot_schema_ucb": bs, "ucb": ucb, "rule3_ucb_le_alpha": ucb <= alpha,
           "descriptive_note": DESCRIPTIVE_NOTE}
    if twoway is not None:
        bw = q_upper(twoway.replicate_means([float(v) for v in values]), conf)
        out.update({"boot_twoway_ucb": bw, "ucb_sensitivity4": max(ucb, bw), "sensitivity4_ucb_le_alpha": max(ucb, bw) <= alpha})
    return out


def paired_difference(a: Sequence[float], b: Sequence[float], template: ClusterResampler,
                      schema: Optional[ClusterResampler] = None, level: float = 0.95,
                      flip_template: Optional[ClusterSignFlip] = None,
                      flip_schema: Optional[ClusterSignFlip] = None,
                      twoway: Optional[TwoWayResampler] = None) -> dict:
    """Mean of (a - b) per document: cluster-bootstrap interval(s) at ``level`` plus sign-flip p-value(s).

    ``p`` is the confirmatory p-value: the two-way null-centred bootstrap p-value when ``twoway`` is supplied,
    otherwise the larger of the one-way sign-flip p-values supplied.  ``p_boot_tailcount_template`` is
    descriptive only."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    if len(a) == 0:
        return {"n": 0, "note": "empty population"}
    d = [float(x) - float(y) for x, y in zip(a, b)]
    out = {"n": len(d), "mean_difference": sum(d) / len(d), "level": level}
    reps = template.replicate_means(d)
    out["ci_template"] = list(q_interval(reps, level))
    out["p_boot_tailcount_template"] = boot_tailcount_two_sided(reps)
    if schema is not None:
        out["ci_schema"] = list(q_interval(schema.replicate_means(d), level))
    ps = []
    if twoway is not None:
        out["ci_twoway"] = list(q_interval(twoway.replicate_means(d), level))
        out["p_twoway_null_centred"] = twoway.p_null_centred(d)
        out["twoway_skipped_replicates"] = twoway.n_skipped
    if flip_template is not None:
        out["p_signflip_template"] = flip_template.p_value(d)
        out["p_signflip_template_min_attainable"] = flip_template.p_min
        ps.append(out["p_signflip_template"])
    if flip_schema is not None:
        out["p_signflip_schema"] = flip_schema.p_value(d)
        out["p_signflip_schema_min_attainable"] = flip_schema.p_min
        ps.append(out["p_signflip_schema"])
    if twoway is not None:
        out["p"] = out["p_twoway_null_centred"]
    elif ps:
        out["p"] = max(ps)
    return out


def matched(ci: Sequence[float], delta: float) -> bool:
    """Equivalence in the protocol sense: the whole interval inside [-delta, +delta]."""
    return (-delta) <= ci[0] and ci[1] <= delta


def mcnemar_counts(a: Sequence[int], b: Sequence[int]) -> tuple[int, int]:
    """(b_only, a_only): pairs where only ``a`` / only ``b`` has the event."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    return (sum(1 for x, y in zip(a, b) if x and not y), sum(1 for x, y in zip(a, b) if y and not x))
