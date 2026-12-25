import math

import pytest

from ragshield.m5 import stats as S
from ragshield.policy.metrics import cp_upper as m4_cp_upper


# ---- Clopper-Pearson, checked against independent references
@pytest.mark.parametrize("x,n", [(0, 59), (0, 1500), (1, 100), (5, 300), (20, 1500), (60, 1500), (299, 300)])
def test_cp_upper_matches_beta_quantile(x, n):
    stats = pytest.importorskip("scipy.stats")
    ref = stats.beta.ppf(0.95, x + 1, n - x)
    assert S.cp_upper(x, n) == pytest.approx(ref, abs=1e-9)
    assert S.cp_upper(x, n) == pytest.approx(m4_cp_upper(x, n), abs=1e-9)  # agrees with the M4 implementation


@pytest.mark.parametrize("x,n", [(1, 50), (5, 300), (40, 600)])
def test_cp_lower_and_two_sided_match_beta(x, n):
    stats = pytest.importorskip("scipy.stats")
    assert S.cp_lower(x, n, 0.975) == pytest.approx(stats.beta.ppf(0.025, x, n - x + 1), abs=1e-9)
    lo, hi = S.cp_two_sided(x, n, 0.95)
    assert lo == pytest.approx(stats.beta.ppf(0.025, x, n - x + 1), abs=1e-9)
    assert hi == pytest.approx(stats.beta.ppf(0.975, x + 1, n - x), abs=1e-9)


def test_cp_closed_forms_and_edges():
    assert S.cp_upper(0, 59) == pytest.approx(1 - 0.05 ** (1 / 59), abs=1e-9)  # rule-of-three case
    assert S.cp_upper(10, 10) == 1.0 and S.cp_lower(0, 10) == 0.0
    for bad in ((0, 0), (-1, 5), (6, 5)):
        with pytest.raises(ValueError):
            S.cp_upper(*bad)


# ---- exact McNemar
def test_mcnemar_hand_values():
    assert S.mcnemar_exact(1, 5) == pytest.approx(2 * 7 / 64)  # P(X<=1 | n=6) = 7/64
    assert S.mcnemar_exact(0, 0) == 1.0
    assert S.mcnemar_exact(3, 3) == 1.0
    assert S.mcnemar_exact(0, 10) == pytest.approx(2 / 1024)
    stats = pytest.importorskip("scipy.stats")
    for b, c in [(2, 9), (7, 7), (0, 4), (13, 30)]:
        assert S.mcnemar_exact(b, c) == pytest.approx(stats.binomtest(min(b, c), b + c, 0.5).pvalue, abs=1e-12)
    with pytest.raises(ValueError):
        S.mcnemar_exact(-1, 2)


def test_mcnemar_counts():
    assert S.mcnemar_counts([1, 1, 0, 0, 1], [0, 1, 1, 0, 0]) == (2, 1)
    with pytest.raises(ValueError):
        S.mcnemar_counts([1], [1, 0])


# ---- Holm
def test_holm_known_example_and_properties():
    assert S.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert S.holm([0.5]) == [0.5]
    assert S.holm([0.4, 0.4, 0.4]) == pytest.approx([1.0, 1.0, 1.0])
    assert S.holm([0.0, 0.2]) == [0.0, 0.2]  # step 2 multiplies by (m - 1) = 1
    adj = S.holm([0.001, 0.2, 0.01])
    assert adj == pytest.approx([0.003, 0.2, 0.02])
    assert all(a >= p for a, p in zip(adj, [0.001, 0.2, 0.01]))
    assert S.holm([]) == []
    with pytest.raises(ValueError):
        S.holm([1.2])


# ---- bootstrap: reproducibility and verification on a case with an exactly known distribution
def test_bootstrap_reproducible_and_seed_sensitive():
    keys = ["a"] * 3 + ["b"] * 2 + ["c"] * 4
    vals = [1, 0, 1, 1, 1, 0, 0, 0, 1]
    r1 = S.ClusterResampler(keys, 500, 7).replicate_means(vals)
    r2 = S.ClusterResampler(keys, 500, 7).replicate_means(vals)
    r3 = S.ClusterResampler(keys, 500, 8).replicate_means(vals)
    assert r1 == r2 and r1 != r3
    # permuting document order does not change the resampling (clusters are sorted by name)
    perm = list(reversed(range(9)))
    r4 = S.ClusterResampler([keys[i] for i in perm], 500, 7).replicate_means([vals[i] for i in perm])
    assert r1 == pytest.approx(r4)


def test_bootstrap_distribution_matches_exact_two_cluster_case():
    # cluster A: 3 docs, all events; cluster B: 1 doc, no event.  Resampling 2 clusters gives
    # AA -> 1, AB or BA -> 3/4, BB -> 0 with probabilities 1/4, 1/2, 1/4.
    rs = S.ClusterResampler(["A", "A", "A", "B"], 40000, 11)
    reps = rs.replicate_means([1, 1, 1, 0])
    assert set(round(r, 10) for r in reps) == {0.0, 0.75, 1.0}
    share = lambda v: sum(1 for r in reps if round(r, 10) == v) / len(reps)
    assert share(1.0) == pytest.approx(0.25, abs=0.01)
    assert share(0.75) == pytest.approx(0.5, abs=0.01)
    assert share(0.0) == pytest.approx(0.25, abs=0.01)


def test_bootstrap_degenerate_when_no_events_and_cp_covers_it():
    keys = [f"t{i % 10}" for i in range(200)]
    vals = [0] * 200
    d = S.describe_rate(vals, S.ClusterResampler(keys, 1000, 1), S.ClusterResampler(keys, 1000, 2))
    assert d["boot_template_ucb"] == 0.0 and d["cp_ucb"] > 0.0 and d["ucb_max"] == d["cp_ucb"]


def test_percentile_rules():
    reps = list(range(1, 101))  # 1..100
    assert S.q_upper(reps, 0.95) == 95
    assert S.q_interval(reps, 0.95) == (3, 98)  # idx floor(.025*100)=2 -> 3 ; ceil(.975*100)-1=97 -> 98
    # descriptive CI-inversion tail count (NOT a null p-value; see test_ordinary_bootstrap_tail_count_is_not_a_valid_p_value)
    assert S.boot_tailcount_two_sided([-1.0] * 50 + [1.0] * 50) == pytest.approx(min(1.0, 2 * min(51 / 101, 51 / 101)))
    assert S.boot_tailcount_two_sided([0.5] * 100) == pytest.approx(2 * (1 / 101))
    assert S.boot_tailcount_two_sided([0.0] * 10) == 1.0


def test_resampler_validation():
    with pytest.raises(ValueError):
        S.ClusterResampler([], 10, 1)
    with pytest.raises(ValueError):
        S.ClusterResampler(["a"], 0, 1)
    with pytest.raises(ValueError):
        S.ClusterResampler(["a", "b"], 5, 1).replicate_means([1.0])
    assert S.derive_seed(1, "x") == S.derive_seed(1, "x") != S.derive_seed(1, "y") != S.derive_seed(2, "y")


# ---- paired difference, certification, matching
def make(n_clusters=12, per=10):
    keys = [f"t{i // per}" for i in range(n_clusters * per)]
    return keys, S.ClusterResampler(keys, 2000, 3), S.ClusterResampler([f"s{i % 4}" for i in range(n_clusters * per)], 2000, 4)


def test_paired_difference_correctness():
    keys, t, s = make()
    a = [0.9] * 120
    b = [0.7] * 120
    d = S.paired_difference(a, b, t, s)
    assert d["mean_difference"] == pytest.approx(0.2)
    lo, hi = d["ci_template"]
    assert lo == hi == pytest.approx(0.2) and d["p_boot_tailcount_template"] == pytest.approx(2 / 2001)
    # identical conditions: zero difference, p = 1, matched
    z = S.paired_difference(a, a, t, s)
    assert z["mean_difference"] == 0.0 and z["p_boot_tailcount_template"] == 1.0 and S.matched(z["ci_template"], 0.01)
    # direction: swapping flips the sign
    assert S.paired_difference(b, a, t)["mean_difference"] == pytest.approx(-0.2)
    with pytest.raises(ValueError):
        S.paired_difference([1.0], [1.0, 2.0], t)


def test_paired_difference_with_noise_ci_contains_sample_mean():
    import random
    rng = random.Random(5)
    keys, t, s = make(30, 10)
    a = [rng.random() for _ in range(300)]
    b = [x - 0.05 + 0.02 * (rng.random() - 0.5) for x in a]
    d = S.paired_difference(a, b, t, s)
    lo, hi = d["ci_template"]
    assert lo <= d["mean_difference"] <= hi and hi - lo < 0.01 and abs(d["mean_difference"] - 0.05) < 0.005


def test_matching_rule_boundaries():
    assert S.matched((-0.01, 0.01), 0.01)
    assert S.matched((-0.005, 0.009), 0.01)
    assert not S.matched((-0.011, 0.0), 0.01) and not S.matched((0.0, 0.0101), 0.01)


def test_assess_target_uses_the_maximum_of_three_bounds():
    keys, t, s = make()
    vals = [0] * 120
    c = S.assess_target(vals, 0.05, t, s)
    assert c["rule3_ucb_le_alpha"] and c["ucb"] == max(c["cp_ucb"], c["boot_template_ucb"], c["boot_schema_ucb"]) == c["cp_ucb"]
    many = [1] * 12 + [0] * 108  # 10%
    c2 = S.assess_target(many, 0.05, t, s)
    assert not c2["rule3_ucb_le_alpha"] and c2["ucb"] > 0.05
    # certification flips on the boundary of the maximum
    cp_only = S.cp_upper(0, 120)
    assert S.assess_target(vals, cp_only + 1e-6, t, s)["rule3_ucb_le_alpha"] and not S.assess_target(vals, cp_only - 1e-6, t, s)["rule3_ucb_le_alpha"]
    assert S.assess_target([], 0.05, t, s)["rule3_ucb_le_alpha"] is False


def test_small_cells_return_counts_only():
    keys = ["a"] * 10
    d = S.describe_rate([1, 0] * 5, S.ClusterResampler(keys, 100, 1), None)
    assert d == {"n": 10, "x": 5, "rate": 0.5, "note": "fewer than 30 documents: counts only"}
    assert S.describe_rate([], None, None)["rate"] is None


# ======================================================================================================
# Amendment 0.4: null-distribution p-values (cluster sign-flip, two-way null-centred bootstrap)
# ======================================================================================================
import itertools
import random as _random


def _brute_signflip_p(cluster_sums):
    """Independent reference: enumerate every sign vector explicitly."""
    t = abs(sum(cluster_sums))
    hits = sum(1 for sg in itertools.product((1, -1), repeat=len(cluster_sums))
               if abs(sum(e * x for e, x in zip(sg, cluster_sums))) >= t - 1e-12)
    return hits / 2 ** len(cluster_sums)


def test_signflip_exact_matches_brute_force_and_hand_values():
    # three clusters, all favour X: only the all-plus and all-minus sign vectors reach |T| -> 2/8
    keys = ["a", "a", "b", "b", "c", "c"]
    f = S.ClusterSignFlip(keys, 100, 1)
    assert f.exact and f.p_value([1.0] * 6) == pytest.approx(0.25) and f.p_min == pytest.approx(0.25)
    # sums (1, 2, 3): |T| = 6 reached only by all-same signs; sums (3, -3, 0.5): |T|=0.5
    assert S.ClusterSignFlip(["a", "b", "c"], 10, 1).p_value([1.0, 2.0, 3.0]) == pytest.approx(0.25)
    g = S.ClusterSignFlip(["a", "b", "c"], 10, 1)
    assert g.p_value([3.0, -3.0, 0.5]) == pytest.approx(_brute_signflip_p([3.0, -3.0, 0.5]))
    # symmetric/zero difference -> p = 1; empty-difference clusters are harmless
    assert f.p_value([0.0] * 6) == 1.0
    rng = _random.Random(2)
    for k in (2, 5, 9):
        sums = [round(rng.uniform(-3, 3), 3) for _ in range(k)]
        h = S.ClusterSignFlip([f"c{i}" for i in range(k)], 10, 1)
        assert h.p_value(sums) == pytest.approx(_brute_signflip_p(sums))
    # whole clusters flip together: documents of one cluster never get different signs
    k2 = S.ClusterSignFlip(["a", "a", "b"], 10, 1)
    assert k2.p_value([1.0, 1.0, 1.0]) == pytest.approx(_brute_signflip_p([2.0, 1.0]))


def test_signflip_monte_carlo_agrees_with_exact_distribution():
    # 24 integer cluster sums: the exact null distribution of sum(+-s) by dynamic programming (independent method)
    rng = _random.Random(11)
    sums = [rng.randint(1, 9) for _ in range(24)]
    dist = {0: 1}
    for s_ in sums:
        nd = {}
        for v, c in dist.items():
            nd[v + s_] = nd.get(v + s_, 0) + c
            nd[v - s_] = nd.get(v - s_, 0) + c
        dist = nd
    obs = 40
    exact = sum(c for v, c in dist.items() if abs(v) >= obs) / 2 ** 24
    keys = [f"c{i}" for i in range(24)]
    # make the observed total equal 40 by adjusting nothing: compute the realised total and compare with its own exact tail
    obs = abs(sum(sums))
    exact = sum(c for v, c in dist.items() if abs(v) >= obs) / 2 ** 24
    f = S.ClusterSignFlip(keys, 20000, 5)
    assert not f.exact
    assert f.p_value([float(x) for x in sums]) == pytest.approx(exact, abs=0.015)
    assert f.p_min == pytest.approx(1 / 20001)


def test_ordinary_bootstrap_tail_count_is_not_a_valid_p_value():
    """Three clusters that all favour X: the tail count says ~1/B, the exact randomisation p is 0.25."""
    keys = ["a"] * 10 + ["b"] * 10 + ["c"] * 10
    vals = [1.0] * 30
    old = S.boot_tailcount_two_sided(S.ClusterResampler(keys, 10000, 1).replicate_means(vals))
    new = S.ClusterSignFlip(keys, 10000, 1).p_value(vals)
    assert old < 0.001 and new == pytest.approx(0.25)


def test_signflip_null_calibration_small_simulation():
    rng = _random.Random(123)
    rej = 0
    sims = 400
    for _ in range(sims):
        keys = [f"c{i // 8}" for i in range(96)]  # 12 clusters
        eff = {f"c{j}": rng.gauss(0, 1) for j in range(12)}
        vals = [eff[k] + rng.gauss(0, 1) for k in keys]
        f = S.ClusterSignFlip(keys, 100, 1)
        rej += f.p_value(vals) <= 0.05
    assert rej / sims <= 0.07  # exact test: level <= 0.05 up to Monte Carlo error of the 400 simulations


def test_signflip_validation_and_determinism():
    with pytest.raises(ValueError):
        S.ClusterSignFlip([], 10, 1)
    with pytest.raises(ValueError):
        S.ClusterSignFlip(["a"], 0, 1)
    with pytest.raises(ValueError):
        S.ClusterSignFlip(["a", "b"], 5, 1).p_value([1.0])
    keys = [f"c{i % 20}" for i in range(100)]
    v = [(-1.0) ** i * (i % 7) for i in range(100)]
    assert S.ClusterSignFlip(keys, 500, 9).p_value(v) == S.ClusterSignFlip(keys, 500, 9).p_value(v)
    assert S.ClusterSignFlip(["a"], 5, 1).p_value([2.0]) == 1.0  # a single cluster can never reject


def _tw_data(rng, n=60, nt=6, ns=5):
    tk = [f"t{rng.randrange(nt)}" for _ in range(n)]
    sk = [f"s{rng.randrange(ns)}" for _ in range(n)]
    return tk, sk


def test_twoway_replicates_match_independent_per_document_computation():
    rng = _random.Random(4)
    tk, sk = _tw_data(rng)
    vals = [rng.random() for _ in tk]
    tw = S.TwoWayResampler(tk, sk, 50, 7)
    reps = tw.replicate_means(vals)
    tn, sn = tw.tnames, tw.snames
    ref = []
    for wt, ws in zip(tw.wt, tw.ws):
        w = [wt[tn.index(a)] * ws[sn.index(c)] for a, c in zip(tk, sk)]  # per-document weights (no cell aggregation)
        if sum(w) == 0:
            continue
        ref.append(sum(x * y for x, y in zip(w, vals)) / sum(w))
    assert reps == pytest.approx(ref)
    # each factor is resampled with replacement from its own clusters: counts sum to the number of clusters
    assert all(sum(w) == tw.kt for w in tw.wt) and all(sum(w) == tw.ks for w in tw.ws)
    # draws are uniform on clusters: the average multiplicity is 1
    big = S.TwoWayResampler(tk, sk, 4000, 3)
    assert sum(w[0] for w in big.wt) / 4000 == pytest.approx(1.0, abs=0.06)


def test_twoway_reproducibility_pairing_and_validation():
    rng = _random.Random(8)
    tk, sk = _tw_data(rng)
    v = [rng.random() for _ in tk]
    a, b = S.TwoWayResampler(tk, sk, 200, 5), S.TwoWayResampler(tk, sk, 200, 5)
    assert a.replicate_means(v) == b.replicate_means(v) and a.p_null_centred(v) == b.p_null_centred(v)
    assert a.replicate_means(v) != S.TwoWayResampler(tk, sk, 200, 6).replicate_means(v)
    # same draws for every series: a constant series has constant replicates
    assert set(a.replicate_means([0.25] * len(tk))) == {0.25} or max(a.replicate_means([0.25] * len(tk))) - 0.25 < 1e-12
    with pytest.raises(ValueError):
        S.TwoWayResampler([], [], 5, 1)
    with pytest.raises(ValueError):
        S.TwoWayResampler(["a"], ["a", "b"], 5, 1)
    with pytest.raises(ValueError):
        S.TwoWayResampler(["a"], ["a"], 0, 1)
    with pytest.raises(ValueError):
        a.replicate_means([1.0])


def test_twoway_p_value_edge_cases():
    rng = _random.Random(9)
    tk, sk = _tw_data(rng, n=200, nt=12, ns=10)
    tw = S.TwoWayResampler(tk, sk, 999, 3)
    assert tw.p_null_centred([0.0] * 200) == 1.0                         # identical conditions
    assert tw.p_null_centred([0.3] * 200) == pytest.approx(1 / 1000)       # constant strong effect: smallest attainable
    noisy = [rng.gauss(0, 1) for _ in range(200)]
    assert 0.0 < tw.p_null_centred(noisy) <= 1.0
    # direction-free: negating the data leaves a two-sided p unchanged
    assert tw.p_null_centred([-x for x in noisy]) == tw.p_null_centred(noisy)


def test_twoway_skips_empty_replicates_and_reports_them():
    # two templates, two schemas, documents only on the diagonal cells: off-diagonal draws can have zero weight
    tw = S.TwoWayResampler(["a", "b"] * 5, ["x", "y"] * 5, 500, 2)
    assert tw.n_skipped > 0 and len(tw.replicate_means([1.0] * 10)) == 500 - tw.n_skipped


def test_paired_difference_confirmatory_p_precedence():
    rng = _random.Random(1)
    tk, sk = _tw_data(rng, n=120, nt=8, ns=6)
    t, s = S.ClusterResampler(tk, 300, 1), S.ClusterResampler(sk, 300, 2)
    ft, fs = S.ClusterSignFlip(tk, 300, 3), S.ClusterSignFlip(sk, 300, 4)
    tw = S.TwoWayResampler(tk, sk, 300, 5)
    a = [rng.random() for _ in tk]
    b = [x - 0.1 for x in a]
    d = S.paired_difference(a, b, t, s, 0.98333, ft, fs, tw)
    assert d["p"] == d["p_twoway_null_centred"] and {"ci_template", "ci_schema", "ci_twoway"} <= set(d)
    assert d["p_signflip_template"] > 0 and d["p_signflip_schema"] > 0
    d2 = S.paired_difference(a, b, t, s, 0.95, ft, fs)  # no two-way: conservative max of the one-way tests
    assert d2["p"] == max(d2["p_signflip_template"], d2["p_signflip_schema"])
    assert "p" not in S.paired_difference(a, b, t)


def test_crossed_dependence_calibration_small_simulation():
    """One-way tests are miscalibrated under crossed template x schema effects; the two-way bootstrap is not.

    Deterministic small-scale replication of ragshield.m5.validate_stats (full-scale results are in
    artifacts/m5_stats_validation.json)."""
    from ragshield.m5 import validate_stats as V
    rng = _random.Random(2024)
    sc = V.SCENARIOS["crossed_normal"]
    sims, b, n = 150, 199, 600
    rej_two, rej_tmpl = 0, 0
    for _ in range(sims):
        tk, sk = V._design(rng, n, 20, 16)
        vals = V._sample(rng, sc, tk, sk, 0.0)
        rej_two += S.TwoWayResampler(tk, sk, b, rng.getrandbits(40)).p_null_centred(vals) <= 0.05
        rej_tmpl += S.ClusterSignFlip(tk, b, rng.getrandbits(40)).p_value(vals) <= 0.05
    assert rej_tmpl / sims >= 0.12            # one-way test is anti-conservative under crossed dependence
    assert rej_two / sims <= 0.10             # two-way bootstrap is close to nominal


def test_validation_artifact_records_the_calibration_claims_made_in_the_protocol():
    import json
    from pathlib import Path
    r = json.loads((Path(__file__).resolve().parents[1] / "artifacts/m5_stats_validation.json").read_text())
    assert r["few_cluster_example"]["old_tailcount_p"] < 0.001 and r["few_cluster_example"]["signflip_exact_p"] == 0.25
    cn = r["scenarios"]["crossed_normal"]["reject_rate_under_H0"]
    assert cn["twoway_null_centred"] <= 0.09 and cn["signflip_template"] >= 0.12 and cn["old_tailcount_template"] >= 0.12
    assert r["scenarios"]["schema_only"]["reject_rate_under_H0"]["signflip_template"] >= 0.3
    assert r["scenarios"]["template_only"]["reject_rate_under_H0"]["signflip_schema"] >= 0.3
    assert r["n_sims"] >= 400
    for row in r["rare_event_ucb"].values():  # documented claim: CP and the 3-bound rule under-cover under heterogeneity
        cov = row["coverage_of_true_rate"]
        assert cov["cp"] < 0.95 and cov["max_four"] >= cov["max_three"] >= cov["cp"] - 0.001
    assert r["rare_event_ucb"]["heterogeneity_sd_2.5"]["coverage_of_true_rate"]["cp"] < 0.75
    cm = r["scenarios"]["crossed_normal"]["coverage_of_true_mean_0"]
    assert cm["twoway_boot"] >= 0.90 and cm["template_boot"] <= 0.85


def test_assess_target_reports_two_way_bound_without_changing_the_decision_rule():
    rng = _random.Random(3)
    tk, sk = _tw_data(rng, n=300, nt=12, ns=10)
    vals = [1 if rng.random() < 0.03 else 0 for _ in tk]
    t, s_ = S.ClusterResampler(tk, 500, 1), S.ClusterResampler(sk, 500, 2)
    tw = S.TwoWayResampler(tk, sk, 500, 3)
    base = S.assess_target(vals, 0.05, t, s_)
    ext = S.assess_target(vals, 0.05, t, s_, 0.95, tw)
    assert {k: ext[k] for k in base} == base and "boot_twoway_ucb" not in base
    assert ext["boot_twoway_ucb"] == S.q_upper(tw.replicate_means([float(v) for v in vals]), 0.95)
    assert ext["ucb_sensitivity4"] == max(base["ucb"], ext["boot_twoway_ucb"])
    assert ext["sensitivity4_ucb_le_alpha"] == (ext["ucb_sensitivity4"] <= 0.05) and ext["rule3_ucb_le_alpha"] == (base["ucb"] <= 0.05)


# ======================================================================================================
# Amendment 0.5: explicit verification of the H2 procedure
# ======================================================================================================
def test_h2_null_centering_is_correct():
    rng = _random.Random(21)
    tk, sk = _tw_data(rng, n=150, nt=9, ns=7)
    v = [rng.gauss(0.3, 1) for _ in tk]
    tw = S.TwoWayResampler(tk, sk, 400, 5)
    m = sum(v) / len(v)
    # manual p-value from centred data
    reps = tw.replicate_means([x - m for x in v])
    manual = (1 + sum(1 for r in reps if abs(r) >= abs(m) - 1e-12)) / (len(reps) + 1)
    assert tw.p_null_centred(v) == pytest.approx(manual)
    # centring removes the location: shifting the data changes the replicates of the centred values by nothing
    shifted = [x + 5.0 for x in v]
    ms = sum(shifted) / len(shifted)
    assert tw.replicate_means([x - ms for x in shifted]) == pytest.approx(reps)
    # the centred replicates are centred (average over draws near 0 relative to the spread of the data)
    assert abs(sum(reps) / len(reps)) < 0.1 * (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5
    # ... while ordinary replicates are centred near the OBSERVED mean, which is the reason the old tail count was invalid
    ord_reps = tw.replicate_means(v)
    assert abs(sum(ord_reps) / len(ord_reps) - m) < 0.1 and abs(m) > 0.15


def test_h2_paired_resampling_uses_identical_weights_for_both_conditions():
    rng = _random.Random(22)
    tk, sk = _tw_data(rng, n=100, nt=8, ns=6)
    a = [rng.random() for _ in tk]
    b = [rng.random() for _ in tk]
    tw = S.TwoWayResampler(tk, sk, 300, 6)
    ra, rb = tw.replicate_means(a), tw.replicate_means(b)
    rd = tw.replicate_means([x - y for x, y in zip(a, b)])
    assert rd == pytest.approx([x - y for x, y in zip(ra, rb)])  # linearity: same draws for both conditions
    t1 = S.ClusterResampler(tk, 300, 3)
    assert t1.replicate_means([x - y for x, y in zip(a, b)]) == pytest.approx(
        [x - y for x, y in zip(t1.replicate_means(a), t1.replicate_means(b))])


def test_h2_crossed_assignments_weight_documents_by_both_factors():
    # documents (t0,s0), (t0,s1), (t1,s0): a draw that omits s1 must give the (t0,s1) document zero weight
    tw = S.TwoWayResampler(["t0", "t0", "t1"], ["s0", "s1", "s0"], 200, 1)
    ti = {k: i for i, k in enumerate(tw.tnames)}
    si = {k: i for i, k in enumerate(tw.snames)}
    vals = [1.0, 10.0, 100.0]
    got = tw.replicate_means(vals)
    ref = []
    for wt, ws in zip(tw.wt, tw.ws):
        w = [wt[ti["t0"]] * ws[si["s0"]], wt[ti["t0"]] * ws[si["s1"]], wt[ti["t1"]] * ws[si["s0"]]]
        if sum(w) == 0:
            continue
        ref.append(sum(x * y for x, y in zip(w, vals)) / sum(w))
    assert got == pytest.approx(ref)
    assert any(ws[si["s1"]] == 0 for ws in tw.ws)  # such draws occur


def test_h2_zero_weight_replicates_are_skipped_and_the_p_denominator_uses_retained_replicates():
    tw = S.TwoWayResampler(["a", "b"] * 6, ["x", "y"] * 6, 300, 4)
    assert tw.n_skipped > 0
    vals = [0.4, -0.1, 0.9, 0.2, -0.3, 0.8, 0.5, 0.1, -0.2, 0.7, 0.3, 0.6]
    m = sum(vals) / len(vals)
    reps = tw.replicate_means([x - m for x in vals])
    assert len(reps) == 300 - tw.n_skipped
    expect = (1 + sum(1 for r in reps if abs(r) >= abs(m) - 1e-12)) / (len(reps) + 1)
    assert tw.p_null_centred(vals) == pytest.approx(expect)


def test_h2_two_sided_tail_counts_ties_and_both_directions():
    tw = S.TwoWayResampler([f"t{i}" for i in range(10)] * 3, [f"s{i}" for i in range(3)] * 10, 200, 2)
    v = [(-1.0) ** i for i in range(30)]
    assert tw.p_null_centred(v) == tw.p_null_centred([-x for x in v])
    assert 0.0 < tw.p_null_centred(v) <= 1.0
    # observed mean exactly 0 -> every replicate of the centred data satisfies |r| >= 0 -> p = 1
    assert tw.p_null_centred([1.0, -1.0] * 15) == 1.0


def test_h2_holm_applied_to_confirmatory_p_values_end_to_end_formula():
    ps = [0.0004, 0.03, 0.2]
    assert S.holm(ps) == pytest.approx([0.0012, 0.06, 0.2])
    assert S.holm([0.2, 0.0004, 0.03]) == pytest.approx([0.2, 0.0012, 0.06])
    assert S.holm([0.5, 0.5, 0.5]) == pytest.approx([1.0, 1.0, 1.0])  # 3*0.5 capped at 1, then monotone


def test_2000_repetition_validation_artifact_supports_the_documented_claims():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    r = json.loads((root / "artifacts/m5_stats_validation_2000.json").read_text())
    old = json.loads((root / "artifacts/m5_stats_validation.json").read_text())
    assert r["n_sims"] == 2000 and r["seed"] == 20261222 and old["n_sims"] == 600
    assert set(r["scenarios"]) == {"crossed_normal", "template_only", "schema_only", "skewed_cluster_effects"}
    for name, v in r["scenarios"].items():
        rej, cov = v["reject_rate_under_H0"], v["coverage_of_true_mean_0"]
        mc = v["mc_uncertainty"]["reject_rate_under_H0"]["twoway_null_centred"]
        assert mc["mc_se"] == pytest.approx((rej["twoway_null_centred"] * (1 - rej["twoway_null_centred"]) / 2000) ** 0.5)
        lo, hi = mc["wilson95"]
        assert lo <= rej["twoway_null_centred"] <= hi
        # approximate, near-nominal but not exactly 5%: stated bounds used in the protocol text
        assert 0.04 <= rej["twoway_null_centred"] <= 0.08 and 0.92 <= cov["twoway_boot"] <= 0.96
    cn = r["scenarios"]["crossed_normal"]
    assert cn["reject_rate_under_H0"]["signflip_template"] > 0.10 and cn["coverage_of_true_mean_0"]["template_boot"] < 0.85
    assert r["scenarios"]["template_only"]["reject_rate_under_H0"]["signflip_schema"] > 0.5
    for row in r["rare_event_ucb"].values():
        c = row["coverage_of_true_rate"]
        assert row["n_sims"] == 1000 and c["max_three"] < 0.95 and c["max_four"] < 0.97 and c["max_four"] >= c["max_three"]
    # the 600-repetition artifact is preserved unchanged
    assert old["n_sims"] == 600 and "mc_uncertainty" not in next(iter(old["scenarios"].values()))
