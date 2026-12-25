"""Monte Carlo validation of the M5 inference procedures on SYNTHETIC data only (no dataset is read).

Scenarios are crossed template x schema random-effects designs with the sizes of the real test_primary C
population (n=1500, 33-36 templates, 26 schemas) and a known truth.  For each scenario it reports

* the rejection rate at 0.05 under H0 (mean difference 0) of: the ordinary-bootstrap tail count (OLD, descriptive),
  a null-centred one-way template bootstrap, the one-way cluster sign-flip tests (template, schema, max), and the
  null-centred TWO-WAY (pigeonhole) bootstrap (the confirmatory p-value);
* the coverage of nominal-95% percentile intervals for the mean using template clusters, schema clusters, their
  union, and the two-way bootstrap;
* ``rare_event_ucb``: coverage of one-sided 95% upper bounds for a rare binary rate (about 2%) under crossed
  template x schema heterogeneity (Clopper-Pearson, one-way template/schema bootstraps, their max, two-way); estimand = superpopulation rate;

Run:  PYTHONHASHSEED=0 python -m ragshield.m5.validate_stats --out artifacts/m5_stats_validation.json
Deterministic (fixed seeds).  Results describe these synthetic scenarios, not the real data.
"""
from __future__ import annotations

import argparse
import json
import random
import sys

from . import stats as S


def _design(rng, n, n_t, n_s):
    # uneven template use (some templates much more frequent), schemas roughly uniform, templates and schemas crossed
    w = [1.0 + 3.0 * rng.random() for _ in range(n_t)]
    tot = sum(w)
    t = []
    for _ in range(n):
        u, acc = rng.random() * tot, 0.0
        for j, x in enumerate(w):
            acc += x
            if u <= acc:
                t.append(j)
                break
        else:
            t.append(n_t - 1)
    s = [rng.randrange(n_s) for _ in range(n)]
    return [f"t{x}" for x in t], [f"s{x}" for x in s]


def _gauss(rng):
    return rng.gauss(0.0, 1.0)


def _cexp(rng):  # skewed, mean 0
    return rng.expovariate(1.0) - 1.0


SCENARIOS = {
    "crossed_normal": dict(st=1.0, ss=1.0, se=1.0, eff=_gauss, kind="cont"),
    "template_only": dict(st=1.0, ss=0.0, se=1.0, eff=_gauss, kind="cont"),
    "schema_only": dict(st=0.0, ss=1.0, se=1.0, eff=_gauss, kind="cont"),
    "no_cluster_effect": dict(st=0.0, ss=0.0, se=1.0, eff=_gauss, kind="cont"),
    "sparse_ternary": dict(st=1.0, ss=1.0, se=0.0, eff=_gauss, kind="sparse"),
    "skewed_cluster_effects": dict(st=1.0, ss=1.0, se=1.0, eff=_cexp, kind="cont"),
}


def _sample(rng, sc, tk, sk, shift):
    et, es = {}, {}
    out = []
    for a, b in zip(tk, sk):
        if a not in et:
            et[a] = sc["st"] * sc["eff"](rng)
        if b not in es:
            es[b] = sc["ss"] * sc["eff"](rng)
        if sc["kind"] == "cont":
            out.append(shift + et[a] + es[b] + sc["se"] * rng.gauss(0, 1))
        else:  # mostly zero differences, a few +-1 whose sign follows the cluster effects
            z = et[a] + es[b]
            out.append(shift + (0.0 if rng.random() > 0.08 else (1.0 if z + rng.gauss(0, 1) > 0 else -1.0)))
    return out


def null_centred_boot_p(values, rs: S.ClusterResampler, obs_mean):
    reps = rs.replicate_means([v - obs_mean for v in values])
    t = abs(obs_mean)
    return (1 + sum(1 for r in reps if abs(r) >= t - 1e-12)) / (len(reps) + 1)


def mc_uncertainty(rate, n):
    """Monte Carlo standard error and Wilson 95% interval of an estimated proportion from ``n`` simulations."""
    import math
    se = math.sqrt(rate * (1 - rate) / n)
    z = 1.959964
    c = (rate + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(rate * (1 - rate) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"mc_se": se, "wilson95": [max(0.0, c - h), min(1.0, c + h)]}


def run(n_sims, b, n=1500, n_t=33, n_s=26, seed=20261221, alpha=0.05, scenarios=None):
    result = {"n_sims": n_sims, "B": b, "n": n, "n_template_clusters": n_t, "n_schema_clusters": n_s, "alpha": alpha,
              "scenarios": {}}
    for name, sc in SCENARIOS.items():
        if scenarios and name not in scenarios:
            continue
        rng = random.Random(S.derive_seed(seed, name))
        rej = {k: 0 for k in ("old_tailcount_template", "null_centred_boot_template", "signflip_template",
                              "signflip_schema", "signflip_max", "twoway_null_centred")}
        cov = {k: 0 for k in ("template_boot", "schema_boot", "union", "twoway_boot")}
        for i in range(n_sims):
            tk, sk = _design(rng, n, n_t, n_s)
            vals = _sample(rng, sc, tk, sk, 0.0)
            m = sum(vals) / n
            rt = S.ClusterResampler(tk, b, rng.getrandbits(40))
            rs = S.ClusterResampler(sk, b, rng.getrandbits(40))
            ft = S.ClusterSignFlip(tk, b, rng.getrandbits(40))
            fs = S.ClusterSignFlip(sk, b, rng.getrandbits(40))
            reps_t, reps_s = rt.replicate_means(vals), rs.replicate_means(vals)
            ps = {"old_tailcount_template": S.boot_tailcount_two_sided(reps_t),
                  "null_centred_boot_template": null_centred_boot_p(vals, rt, m),
                  "signflip_template": ft.p_value(vals), "signflip_schema": fs.p_value(vals)}
            ps["signflip_max"] = max(ps["signflip_template"], ps["signflip_schema"])
            tw = S.TwoWayResampler(tk, sk, b, rng.getrandbits(40))
            ps["twoway_null_centred"] = tw.p_null_centred(vals)
            for k, p in ps.items():
                rej[k] += p <= alpha
            lt, ut = S.q_interval(reps_t, 0.95)
            ls, us = S.q_interval(reps_s, 0.95)
            cov["template_boot"] += lt <= 0.0 <= ut  # truth: population mean 0
            cov["schema_boot"] += ls <= 0.0 <= us
            cov["union"] += min(lt, ls) <= 0.0 <= max(ut, us)
            lw, uw = S.q_interval(tw.replicate_means(vals), 0.95)
            cov["twoway_boot"] += lw <= 0.0 <= uw
        result["scenarios"][name] = {"reject_rate_under_H0": {k: v / n_sims for k, v in rej.items()},
                                     "coverage_of_true_mean_0": {k: v / n_sims for k, v in cov.items()},
                                     "mc_uncertainty": {"reject_rate_under_H0": {k: mc_uncertainty(v / n_sims, n_sims) for k, v in rej.items()},
                                                        "coverage_of_true_mean_0": {k: mc_uncertainty(v / n_sims, n_sims) for k, v in cov.items()}}}
    return result


def _calibrate_intercept(target, sd, seed, draws=200000):
    """Intercept a such that E[logistic(a + t + s)] = target over the cluster-effect distribution (reference MC)."""
    import math
    rng = random.Random(seed)
    z = [sd * rng.gauss(0, 1) + sd * rng.gauss(0, 1) for _ in range(draws)]
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        m = sum(1 / (1 + math.exp(-(mid + v))) for v in z) / draws
        lo, hi = (mid, hi) if m < target else (lo, mid)
    return (lo + hi) / 2, sum(1 / (1 + math.exp(-((lo + hi) / 2 + v))) for v in z) / draws


def rare_event_ucb(n_sims, b, n=1500, n_t=33, n_s=26, seed=20261221, target=0.02, sd=1.2):
    """One-sided 95% UCB coverage for a rare binary rate under crossed heterogeneity.

    Unit probability = logistic(a + template_effect + schema_effect).  The estimand is the SUPERPOPULATION rate
    (expectation over new draws of template and schema effects, the target a new dataset version would estimate),
    ~``target``; the intercept ``a`` is calibrated once.  Each simulation draws fresh cluster effects, so the
    count has extra-binomial variance from the cluster effects."""
    import math
    a, truth = _calibrate_intercept(target, sd, S.derive_seed(seed, f"cal{sd}"))
    rng = random.Random(S.derive_seed(seed, f"rare{sd}"))
    cover = {k: 0 for k in ("cp", "template_boot", "schema_boot", "max_three", "twoway_boot", "max_four")}
    mean_ucb = {k: 0.0 for k in cover}
    for _ in range(n_sims):
        tk, sk = _design(rng, n, n_t, n_s)
        et = {k: sd * rng.gauss(0, 1) for k in set(tk)}
        es = {k: sd * rng.gauss(0, 1) for k in set(sk)}
        vals = [1.0 if rng.random() < 1 / (1 + math.exp(-(a + et[x] + es[y]))) else 0.0 for x, y in zip(tk, sk)]
        x = int(sum(vals))
        rt = S.ClusterResampler(tk, b, rng.getrandbits(40))
        rs = S.ClusterResampler(sk, b, rng.getrandbits(40))
        tw = S.TwoWayResampler(tk, sk, b, rng.getrandbits(40))
        u = {"cp": S.cp_upper(x, n), "template_boot": S.q_upper(rt.replicate_means(vals)),
             "schema_boot": S.q_upper(rs.replicate_means(vals)), "twoway_boot": S.q_upper(tw.replicate_means(vals))}
        u["max_three"] = max(u["cp"], u["template_boot"], u["schema_boot"])
        u["max_four"] = max(u["max_three"], u["twoway_boot"])
        for k, v in u.items():
            cover[k] += v >= truth
            mean_ucb[k] += v / n_sims
    return {"target_rate": target, "superpopulation_rate": truth, "coverage_of_true_rate": {k: v / n_sims for k, v in cover.items()},
            "mc_uncertainty": {k: mc_uncertainty(v / n_sims, n_sims) for k, v in cover.items()},
            "mean_ucb": mean_ucb, "n_sims": n_sims}


def few_cluster_example(b=10000):
    """Three clusters that all favour X: the ordinary-bootstrap tail count vs the exact sign-flip p."""
    keys = ["a"] * 10 + ["b"] * 10 + ["c"] * 10
    vals = [1.0] * 30
    rs = S.ClusterResampler(keys, b, 1)
    fl = S.ClusterSignFlip(keys, b, 1)
    return {"old_tailcount_p": S.boot_tailcount_two_sided(rs.replicate_means(vals)),
            "signflip_exact_p": fl.p_value(vals), "exact_enumeration": fl.exact}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--b", type=int, default=999)
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--scenarios", default=None, help="comma-separated subset (default: all)")
    ap.add_argument("--rare-sims", type=int, default=None, help="simulations for the rare-event block (default sims//2; 0 = skip)")
    a = ap.parse_args(argv)
    res = run(a.sims, a.b, seed=a.seed, scenarios=a.scenarios.split(",") if a.scenarios else None)
    res["few_cluster_example"] = few_cluster_example()
    rare = max(100, a.sims // 2) if a.rare_sims is None else a.rare_sims
    if rare > 0:
        res["rare_event_ucb"] = {f"heterogeneity_sd_{sd}": rare_event_ucb(rare, a.b, seed=a.seed, sd=sd) for sd in (0.8, 1.5, 2.5)}
    res["seed"] = a.seed
    text = json.dumps(res, indent=1, sort_keys=True)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
