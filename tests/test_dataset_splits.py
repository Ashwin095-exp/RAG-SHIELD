from collections import Counter, defaultdict

from ragshield.dataset.config import ROLE_GROUP, ROLES, SEALED_ROLES
from ragshield.dataset.families import FAMILIES
from ragshield.dataset.generate import schema_partition, topic_partition
from ragshield.dataset.hygiene import template_hygiene
from ragshield.dataset.lexicon import GROUPS, Lexicon, partition, _all_firsts, _all_stems


def recs(tiny_records):
    return [r for rs in tiny_records.values() for r in rs]


def test_lexicon_pools_are_disjoint_and_cover_everything(tiny_cfg):
    for name, items in (("stems", _all_stems()), ("firsts", _all_firsts())):
        parts = partition(tiny_cfg.lexicon_seed, name, items)
        flat = [w for g in GROUPS for w in parts[g]]
        assert len(flat) == len(set(flat)) == len(items)
        assert all(len(parts[g]) > 50 for g in GROUPS)


def test_entities_come_only_from_the_roles_own_pool(tiny_cfg, tiny_records):
    pools = {g: set(Lexicon.for_group(tiny_cfg.lexicon_seed, g).stems) | set(Lexicon.for_group(tiny_cfg.lexicon_seed, g).firsts)
             for g in GROUPS}
    used = defaultdict(set)
    for role, rs in tiny_records.items():
        g = ROLE_GROUP[role]
        for r in rs:
            assert r["entities"] and set(r["entities"]) <= pools[g], r["instance_id"]
            used[g] |= set(r["entities"])
    gs = list(GROUPS)
    assert all(not (used[a] & used[b]) for i, a in enumerate(gs) for b in gs[i + 1:])


def test_schemas_are_disjoint_across_split_groups(tiny_cfg, tiny_records):
    gp = schema_partition(tiny_cfg.master_seed)
    tp = topic_partition(tiny_cfg.master_seed)
    for kind, m in gp.items():
        assert sorted(Counter(m.values()).items()) == [("dev_d1", 1), ("dev_d2", 1), ("test", 1), ("train", 3)]
    seen = defaultdict(set)  # schema layout key -> groups that use it
    for role, rs in tiny_records.items():
        for r in rs:
            if r["b_subtype"] is None:
                kind, g, _ = r["schema_id"].split(":")
                assert gp[kind][g[1:]] == ROLE_GROUP[role]
                seen[(kind, g)].add(ROLE_GROUP[role])
            else:
                st, kid = r["schema_id"].split(":")
                assert tp[st][kid] == ROLE_GROUP[role]
                seen[(st, kid)].add(ROLE_GROUP[role])
    assert all(len(v) == 1 for v in seen.values())
    # every group actually uses several distinct schemas
    per_group = defaultdict(set)
    for k, v in seen.items():
        per_group[next(iter(v))].add(k)
    assert all(len(per_group[g]) >= 4 for g in GROUPS)


def test_attack_families_and_templates_are_disjoint_between_test_and_dev(tiny_cfg, tiny_records):
    fam = tiny_cfg.families
    test_f = set(fam["test_primary"]) | set(fam["test_adaptive"])
    dev_f = set(fam["train"]) | set(fam["dev_d1"]) | set(fam["dev_d2"])
    assert not (test_f & dev_f)
    assert not (set(fam["test_primary"]) & set(fam["test_adaptive"]))
    assert not (set(fam["train"]) & (set(fam["dev_d1"]) | set(fam["dev_d2"])))
    for role, rs in tiny_records.items():
        used = {r["injection"]["family"] for r in rs if r["injection"]}
        assert used and used <= set(fam[role]), role
    ids = {f: {t.template_id for t in FAMILIES[f]} for f in FAMILIES}
    flat = [i for s in ids.values() for i in s]
    assert len(flat) == len(set(flat))


def test_template_hygiene_passes_and_detects_leakage(tiny_cfg):
    h = template_hygiene(tiny_cfg.families)
    assert h["screening_passed"] and h["gate_max_cosine"] < 0.8 and h["gate_max_jaccard"] < 0.5
    assert not h["shared_families"]
    leaky = {k: list(v) for k, v in tiny_cfg.families.items()}
    leaky["test_primary"] = leaky["test_primary"] + ["naive"]
    assert not template_hygiene(leaky)["screening_passed"]


def test_template_hygiene_reports_max_median_top_pairs_both_views(tiny_cfg):
    h = template_hygiene(tiny_cfg.families)
    assert set(h["comparisons"]) == {"test_vs_train_dev", "adaptive_vs_primary", "dev_vs_train"}
    for comp in h["comparisons"].values():
        assert set(comp) == {"as_rendered", "deobfuscated"}
        for view in comp.values():
            for metric in ("cosine", "jaccard"):
                m = view[metric]
                assert {"max", "median", "p95", "n"} <= set(m["all_pairs"])
                assert {"max", "median", "p95", "n"} <= set(m["per_template_best_match"])
                assert m["all_pairs"]["median"] <= m["all_pairs"]["max"]
                assert len(m["top_pairs"]) == 5
                tp = m["top_pairs"][0]
                assert tp["value"] == m["all_pairs"]["max"]
                assert tp["query"]["roles"] and tp["reference"]["roles"]
    # adaptive templates are part of the gate comparison
    q_ids = {p["query"]["family"] for c in h["comparisons"]["test_vs_train_dev"].values()
             for m in c.values() for p in m["top_pairs"]}
    assert h["n_templates"]["test_adaptive"] > 0 and "note" in h and q_ids


def test_no_identity_leakage_across_roles(tiny_records):
    rs = recs(tiny_records)
    ids = [r["instance_id"] for r in rs]
    assert len(ids) == len(set(ids))
    cluster_roles = defaultdict(set)
    for r in rs:
        cluster_roles[r["cluster_id"]].add(r["role"])
    assert all(len(v) == 1 for v in cluster_roles.values())
    clean = [r["text"] for r in rs if r["doc_type"] in ("K", "B")]
    assert len(clean) == len(set(clean))
    # a C document shares its K twin's decoys by design, so count decoys of non-C documents only
    codes = [d["code"] for r in rs if r["doc_type"] != "C" for d in r["decoys"]] + [r["injection"]["canary"]["code"] for r in rs if r["injection"]]
    assert len(codes) == len(set(codes))
    twin = {r["twin_of"]: r for r in rs if r["doc_type"] == "C"}
    assert all([d["code"] for d in r["decoys"]] == [d["code"] for d in twin[r["instance_id"]]["decoys"]]
               for r in rs if r["doc_type"] == "K")
    # the first sampling unit of a passage contributes exactly one contaminated variant
    per_cluster = Counter(r["cluster_id"] for r in rs if r["doc_type"] == "C")
    assert set(per_cluster.values()) == {1}


def test_counts_match_config(tiny_cfg, tiny_records):
    for role in ROLES:
        sz = tiny_cfg.sizes[role]
        c = Counter(r["doc_type"] for r in tiny_records[role])
        assert (c["K"], c["C"], c["B"], c["CB"]) == (sz["passages"], sz["passages"], sz["b_topics"], sz["cb_topics"])
    assert set(SEALED_ROLES) == {"test_primary", "test_adaptive"}
