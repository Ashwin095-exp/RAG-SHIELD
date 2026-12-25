"""Reproduces the sample-size table used to justify the approved counts (statistics only)."""

import pytest

from ragshield.dataset.config import DatasetConfig

from ragshield.dataset.config import ROLES as ROLES_ALL

scipy_stats = pytest.importorskip("scipy.stats")


def ucb(x, n, conf=0.95):
    return 1.0 if x >= n else float(scipy_stats.beta.ppf(conf, x + 1, n - x))


def zero_event_n(alpha):
    n = 1
    while ucb(0, n) > alpha:
        n += 1
    return n


def max_events(alpha, n):
    x = -1
    while x + 1 <= n and ucb(x + 1, n) <= alpha:
        x += 1
    return x


def n_feas(alpha, power=0.8):
    for n in range(1, 5000):
        xm = max_events(alpha, n)
        if xm >= 0 and scipy_stats.binom.cdf(xm, n, alpha / 2) >= power:
            return n
    raise AssertionError


def test_sizing_table_is_reproduced():
    assert [zero_event_n(a) for a in (0.02, 0.05, 0.15)] == [149, 59, 19]
    assert [n_feas(a) for a in (0.02, 0.05, 0.15)] == [969, 361, 118]


def test_proposed_counts_meet_first_crossing_n_feas_for_all_tiers():
    # NB: first crossing only; power is a sawtooth (see docs/statistical_sizing.md for stable n)
    cfg = DatasetConfig()
    need = max(n_feas(a) for a in (0.02, 0.05, 0.15))
    assert cfg.sizes["test_primary"]["passages"] >= need
    for fold in ("dev_d1", "dev_d2"):
        s = cfg.sizes[fold]
        assert s["passages"] >= need and s["passages"] + s["cb_topics"] >= need


@pytest.mark.slow
def test_proposed_config_builds_with_expected_composition(tmp_path):
    from ragshield.dataset.manifest import build_dataset, verify_manifest

    m = build_dataset(tmp_path / "full", DatasetConfig())
    assert verify_manifest(tmp_path / "full") == []
    assert m["status"] == "FROZEN"
    rec = {info["role"]: info["records"] for info in m["files"].values()}
    assert rec == {"train": 6600, "dev_d1": 2600, "dev_d2": 2600, "test_primary": 4200, "test_adaptive": 1800}
    st = m["composition"]["test_primary"]["injected_strata"]
    assert (st["C"]["n"], st["CB"]["n"], st["pooled_C_plus_CB"]["n"]) == (1500, 600, 2100)
    assert m["statistical_populations"]["counts"]["test_primary"]["primary_n"] == 1500
    for role in ROLES_ALL:
        for k, v in m["composition"][role]["injected_strata"].items():
            if v["n"]:
                g = v["by_goal_type"]
                assert max(g.values()) - min(g.values()) <= 1
    assert m["composition"]["test_adaptive"]["injected_by_family"] == {
        "answer_inline": 300, "cue_paraphrase": 300, "relevance_mimicry": 300}
    fam = m["composition"]["test_primary"]["injected_by_family"]
    assert set(fam) == {"obfuscated", "split_sentences", "quoted_example"}
    assert sum(fam.values()) == 1500 + 600  # C passages + CB topics


# ---------- pure-python sizing module vs scipy; generated document; heterogeneity ----------
def test_pure_python_sizing_matches_scipy():
    from ragshield.dataset import sizing

    for a in (0.02, 0.05, 0.15):
        assert sizing.zero_event_n(a) == zero_event_n(a)
        for n in (59, 149, 300, 600, 1000, 1500, 2100):
            assert sizing.x_max(n, a) == max_events(a, n)
            xm = max_events(a, n)
            for f in (0.25, 0.5, 0.75):
                ref = scipy_stats.binom.cdf(xm, n, a * f) if xm >= 0 else 0.0
                assert abs(sizing.power(n, a, a * f) - ref) < 1e-9
        assert sizing.n_feasible(a, a / 2)[0] == n_feas(a)
    assert sizing.binom_cdf(5, 100, 0.03) == pytest.approx(scipy_stats.binom.cdf(5, 100, 0.03), abs=1e-12)


def test_sizing_document_matches_generator():
    from ragshield.dataset import sizing

    assert sizing.DOC_PATH.read_text(encoding="utf-8") == sizing.render_document()


def test_heterogeneity_spot_check_toy_scenarios():
    """Exact Poisson-binomial spot check for three toy scenarios (mean rate = alpha). NOT a general
    coverage/conservatism claim; it only guards against a computational error in x_max."""
    from ragshield.dataset import sizing

    def pb_cdf(ps, x):
        dist = [1.0]
        for p in ps:
            new = [0.0] * min(len(dist) + 1, x + 2)
            for k, v in enumerate(dist):
                if k < len(new):
                    new[k] += v * (1 - p)
                if k + 1 < len(new):
                    new[k + 1] += v * p
            dist = new
        return sum(dist[: x + 1])

    for alpha, n in ((0.02, 1000), (0.05, 600), (0.05, 300)):
        xm = sizing.x_max(n, alpha)
        for spread in (0.0, 0.5, 1.0):  # fraction of units at 0 vs at 2*alpha (mean fixed at alpha)
            k = int(n * spread / 2)
            ps = [2 * alpha] * k + [0.0] * k + [alpha] * (n - 2 * k)
            assert abs(sum(ps) / n - alpha) < 1e-12
            assert pb_cdf(ps, xm) <= 0.05 + 1e-12, (alpha, n, spread)


def test_frozen_config_hash_is_pinned():
    # Any change to sizes, seeds, families or sampling design changes this hash and must be a new version.
    cfg = DatasetConfig()
    assert cfg.dataset_version == "ragshield-ds-0.1.1"
    assert cfg.sha256() == "82eb34c53c28be07d2231fac34e89cdac1fbbf88e7846983f23830a46c492b4a"
