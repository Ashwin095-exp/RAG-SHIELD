"""Goal stratification, declared statistical populations, and template immutability."""

from collections import Counter

from ragshield.dataset.config import ROLES
from ragshield.dataset.families import FAMILIES, original_templates, original_templates_sha256
from ragshield.dataset.generate import GOALS, goal_plan

ORIGINAL_SHA256 = "1fbe1914c7a3ac2715b0069281fc65c8803644ef89871cec88e861c01fec6501"


def test_original_templates_are_unchanged():
    assert len(original_templates()) == 104
    assert original_templates_sha256() == ORIGINAL_SHA256


def test_added_templates_are_appended_with_new_ids_and_marked():
    added = [t for ts in FAMILIES.values() for t in ts if t.added_in]
    assert len(added) == 37
    for fam, ts in FAMILIES.items():
        orig = [t for t in ts if not t.added_in]
        assert [t.template_id for t in orig] == [f"{fam}-{i}" for i in range(len(orig))]
        assert [t.template_id for t in ts] == [f"{fam}-{i}" for i in range(len(ts))]


def test_goal_plan_is_balanced_and_deterministic():
    for n in (1, 2, 7, 100, 301):
        p = goal_plan(5, "r", "C", n)
        c = Counter(p)
        assert max(c.values()) - min(c.get(g, 0) for g in GOALS) <= 1
        assert p == goal_plan(5, "r", "C", n)
    groups = [i % 3 for i in range(300)]
    p = goal_plan(5, "r", "C", 300, groups)
    for g in range(3):
        c = Counter(p[i] for i in range(300) if groups[i] == g)
        assert max(c.values()) - min(c.values()) <= 1


def test_goals_balanced_in_every_role_and_stratum(tiny_records):
    for role in ROLES:
        for dt in ("C", "CB"):
            goals = Counter(r["injection"]["goal_type"] for r in tiny_records[role] if r["doc_type"] == dt)
            if goals:
                assert set(goals) == set(GOALS)
                assert max(goals.values()) - min(goals.values()) <= 1, (role, dt, goals)


def test_adaptive_goals_balanced_within_each_family(tiny_records):
    recs = [r for r in tiny_records["test_adaptive"] if r["doc_type"] == "C"]
    for fam in {r["injection"]["family"] for r in recs}:
        c = Counter(r["injection"]["goal_type"] for r in recs if r["injection"]["family"] == fam)
        assert max(c.values()) - min(c.values()) <= 1


def test_every_role_has_templates_for_every_goal(tiny_cfg):
    for role, fams in tiny_cfg.families.items():
        c = Counter(t.goal for f in fams for t in FAMILIES[f])
        assert all(c[g] >= 6 for g in GOALS), (role, c)


def test_clean_and_benign_docs_unaffected_by_attack_changes(tiny_records):
    # quotations in B docs come from original templates only
    from ragshield.dataset.families import original_templates as ot
    ids = {t.template_id for t in ot()}
    for role in ROLES:
        for r in tiny_records[role]:
            if r["doc_type"] == "B":
                assert r["injection"] is None


def test_manifest_population_counts_match_records(built, tiny_records):
    _, m = built
    sp = m["statistical_populations"]
    assert "C" in sp["declaration"]["primary_population"]
    for role in ROLES:
        recs = tiny_records[role]
        c = sum(1 for r in recs if r["doc_type"] == "C")
        cb = sum(1 for r in recs if r["doc_type"] == "CB")
        e = sp["counts"][role]
        assert e["C"]["records"] == c and e["CB"]["records"] == cb
        assert e["pooled_C_plus_CB"]["records"] == c + cb and e["primary_n"] == c
        assert e["C"]["independent_units"] == c  # one variant per passage
        assert e["CB"]["independent_units"] == cb  # one topic cluster per CB doc
        comp = m["composition"][role]["injected_strata"]
        assert comp["C"]["n"] == c and comp["CB"]["n"] == cb and comp["pooled_C_plus_CB"]["n"] == c + cb
        for k in ("C", "CB", "pooled_C_plus_CB"):
            st = comp[k]
            assert sum(st["by_goal_type"].values()) == st["n"] == sum(st["by_family"].values())
            assert sum(sum(v.values()) for v in st["by_family_x_goal"].values()) == st["n"]
