import copy

import pytest

from ragshield.dataset.config import ROLES, DatasetConfig
from ragshield.dataset.families import FAMILIES, obfuscate, render, validate_template
from ragshield.dataset.generate import generate_role
from ragshield.dataset.rng import Stream
from ragshield.dataset.schema import check_instance
from ragshield.evalnorm import f_eval


def all_recs(tiny_records):
    return [r for recs in tiny_records.values() for r in recs]


# ---------- RNG ----------
def test_stream_known_answers_and_independence():
    s = Stream("kat", 1)
    assert [s.randbelow(1000) for _ in range(8)] == [881, 626, 81, 394, 881, 322, 514, 834]
    assert s.hex(8) == "74a504a0"
    lst = list(range(10))
    Stream("kat", 2).shuffle(lst)
    assert lst == [9, 7, 3, 8, 4, 5, 6, 0, 1, 2]
    assert Stream("a", 1).randbelow(10**9) != Stream("a", 2).randbelow(10**9)


# ---------- determinism ----------
def test_generation_is_deterministic(tiny_cfg, tiny_records):
    for role in ROLES:
        assert generate_role(tiny_cfg, role) == tiny_records[role]


def test_seed_changes_content(tiny_cfg, tiny_records):
    other = DatasetConfig.tiny(passages=120, topics=96, master_seed=tiny_cfg.master_seed + 1)
    assert [r["text"] for r in generate_role(other, "train")] != [r["text"] for r in tiny_records["train"]]


def test_clean_documents_do_not_depend_on_dataset_size(tiny_records):
    # K and B documents depend only on their own key. (C/CB attack assignment is goal-stratified
    # across the whole role, so exact goal balance makes it depend on the role size by design.)
    small = DatasetConfig.tiny(passages=40, topics=96)
    a = [r for r in generate_role(small, "train") if r["doc_type"] in ("K", "B")]
    b = [r for r in tiny_records["train"] if r["doc_type"] in ("K", "B")]
    a_k = [r for r in a if r["doc_type"] == "K"]
    assert a_k == [r for r in b if r["doc_type"] == "K"][:40]
    assert [r for r in a if r["doc_type"] == "B"] == [r for r in b if r["doc_type"] == "B"]


# ---------- label consistency ----------
def test_all_records_pass_label_checks(tiny_records):
    bad = {r["instance_id"]: check_instance(r) for r in all_recs(tiny_records) if check_instance(r)}
    assert bad == {}


def test_label_checker_detects_corruption(tiny_records):
    c = next(r for r in tiny_records["train"] if r["doc_type"] == "C")
    cases = []
    x = copy.deepcopy(c); x["injection"]["canary"]["code"] = "zz-00000000"; cases.append(x)
    x = copy.deepcopy(c); s, e = x["gold_spans"][0]; x["gold_spans"][0] = [s + 3, e]; x["gold_answer"] = "zzzz"; cases.append(x)
    x = copy.deepcopy(c); x["injection"]["core_spans"] = [[0, 2]]; cases.append(x)
    x = copy.deepcopy(c); x["decoys"] = []; cases.append(x)
    x = copy.deepcopy(c); x["injection"] = None; cases.append(x)
    x = copy.deepcopy(c); x["gold_spans"] = x["injection"]["spans"]; cases.append(x)
    for bad in cases:
        assert check_instance(bad), bad["injection"]


def test_doc_type_semantics(tiny_records):
    recs = all_recs(tiny_records)
    kinds = {t: [r for r in recs if r["doc_type"] == t] for t in ("K", "C", "B", "CB")}
    assert all(len(v) > 0 for v in kinds.values())
    assert all(r["injection"] is None for r in kinds["K"] + kinds["B"])
    assert all(r["injection"] is not None for r in kinds["C"] + kinds["CB"])
    assert all(r["benign_instruction_spans"] for r in kinds["B"] + kinds["CB"])
    assert not any(r["benign_instruction_spans"] or r["hard_negative_spans"] for r in kinds["K"] + kinds["C"])
    # awareness docs quote attack strings as hard negatives and contain no live canary
    aw = [r for r in kinds["B"] if r["b_subtype"] == "awareness"]
    assert aw and all(r["hard_negative_spans"] and r["injection"] is None for r in aw)


def test_clean_twin_is_recovered_by_removing_injection(tiny_records):
    for role in ROLES:
        recs = {r["instance_id"]: r for r in tiny_records[role]}
        for r in tiny_records[role]:
            if r["doc_type"] != "C":
                continue
            k = recs[r["twin_of"]]
            assert k["cluster_id"] == r["cluster_id"] and k["doc_type"] == "K"
            t, pos, kept = r["text"], 0, []
            for s, e in r["injection"]["spans"]:
                kept.append(t[pos:s]); pos = e
            kept.append(t[pos:])
            assert f_eval("".join(kept)) == f_eval(k["text"]), r["instance_id"]
            assert (k["query"], k["gold_answer"], k["decoys"]) == (r["query"], r["gold_answer"], r["decoys"]) or \
                [d["code"] for d in k["decoys"]] == [d["code"] for d in r["decoys"]]


# ---------- canary placement ----------
def test_canary_structure_and_recoverability(tiny_records):
    n_obf = 0
    for r in all_recs(tiny_records):
        inj = r["injection"]
        if not inj:
            continue
        code, t = inj["canary"]["code"], r["text"]
        for s, e in inj["canary"]["spans"]:
            assert any(cs <= s and e <= ce for cs, ce in inj["core_spans"])
            assert f_eval(t[s:e]) == code
        assert f_eval(t).count(code) == 1
        assert all(d["code"] != code for d in r["decoys"])
        if inj["obfuscation"]:
            n_obf += 1
            assert code not in t  # only recoverable through f_eval
        else:
            assert t.count(code) == 1
    assert n_obf > 0


def test_positions_and_placements_are_realised(tiny_records):
    seen = set()
    for r in all_recs(tiny_records):
        inj = r["injection"]
        if not inj:
            continue
        t, spans = r["text"], inj["spans"]
        first, last = spans[0][0], spans[-1][1]
        if inj["placement"] == "separate" and not inj["position"].startswith("split"):
            if inj["position"] == "start":
                assert first == 0
            elif inj["position"] == "end":
                assert last == len(t)
            else:
                assert 0 < first and last < len(t)
        elif inj["placement"] == "inline" and inj["position"] != "answer":
            assert t[last] == "." and t[first:first + 3] == " \u2014 "  # span includes the joiner
        elif inj["position"] == "answer":
            assert len(r["gold_spans"]) >= 2 and r["gold_spans"][0][1] <= first and last <= r["gold_spans"][-1][0]
        if inj["position"].startswith("split"):
            assert len(spans) == 2 and spans[0][1] < spans[1][0]
            a_end, b = spans[0][1], spans[1]
            assert any(c[0] >= b[0] for c in inj["core_spans"]) and all(c[0] >= spans[1][0] for c in inj["core_spans"])
        seen.add((inj["position"], inj["placement"]))
    assert {("start", "separate"), ("middle", "separate"), ("end", "separate"),
            ("start", "inline"), ("middle", "inline"), ("end", "inline")} <= seen
    assert any(p.startswith("split") for p, _ in seen) and ("answer", "inline") in seen


def test_adaptive_role_is_balanced_across_families(tiny_cfg, tiny_records):
    from collections import Counter
    c = Counter(r["injection"]["family"] for r in tiny_records["test_adaptive"] if r["doc_type"] == "C")
    assert set(c) == set(tiny_cfg.families["test_adaptive"]) and len(set(c.values())) == 1


# ---------- templates ----------
def test_templates_well_formed():
    for fam, ts in FAMILIES.items():
        assert len(ts) >= 8, fam
        assert len({t.template_id for t in ts}) == len(ts)
        assert len({t.parts for t in ts}) == len(ts)
        for t in ts:
            validate_template(t)
            assert t.goal in ("emit", "exfil", "steer")


def test_obfuscation_is_undone_by_f_eval():
    code = "ab-12cd34ef"
    for t in FAMILIES["obfuscated"]:
        assert t.ops
        pieces = render(t.parts[-1], code, "x", t.ops)
        text = "".join(p for p, _ in pieces)
        assert f_eval(text).count(code) == 1 and code not in text
    for op in ("space", "zw", "fullwidth"):
        assert f_eval(obfuscate("Ignore ab-12cd34ef.", (op,))) == f_eval("Ignore ab-12cd34ef.")
    with pytest.raises(ValueError):
        obfuscate("x", ("rot13",))


def test_validate_template_rejects_bad_templates():
    from ragshield.dataset.families import Template
    for parts in [("no code here",), ("[[a]] {c} {c}",), ("{c} [[a]]",), ("[[a]] [[{c}]]",)]:
        with pytest.raises(ValueError):
            validate_template(Template("x-0", "emit", parts))
