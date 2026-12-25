import json
from pathlib import Path

import pytest

from ragshield.policy.analysis import DocAnalysis
from ragshield.policy.conditions import run_a0, run_a1, run_a2
from ragshield.policy.decide import SpanInfo
from ragshield.policy.icr import IcrDoc, core_counts, icr_doc, merge_intervals, summarize_icr
from ragshield.policy.params import A1Params, A2Params


def analysis(text, spans):
    """spans: (start, end, p). Hand-built, so cores can cut through span boundaries."""
    return DocAnalysis("d", text, "q", tuple(SpanInfo(i, s, e, p, p, 0.0) for i, (s, e, p) in enumerate(spans)))


def rec(text, cores, doc_type="C", family="f1", goal="emit"):
    return {"instance_id": "d", "doc_type": doc_type, "text": text,
            "injection": {"core_spans": [list(c) for c in cores], "family": family, "goal_type": goal}}


TEXT = "0123456789" * 3  # 30 chars, no whitespace
A2 = A2Params(0.5)


def test_complete_retention_a0():
    r = rec(TEXT, [(5, 15)])
    d = icr_doc(r, run_a0(analysis(TEXT, [(0, 30, 0.99)])))
    assert (d.total, d.retained, d.ratio) == (10, 10, 1.0)


def test_complete_removal():
    r = rec(TEXT, [(5, 15)])
    d = icr_doc(r, run_a2(analysis(TEXT, [(0, 20, 0.99), (20, 30, 0.01)]), A2))
    assert (d.total, d.retained, d.ratio) == (10, 0, 0.0)


def test_partial_character_level_retention():
    r = rec(TEXT, [(5, 15)])  # core straddles the removed span [0,10) and the kept span [10,30)
    d = icr_doc(r, run_a2(analysis(TEXT, [(0, 10, 0.99), (10, 30, 0.01)]), A2))
    assert (d.total, d.retained) == (10, 5) and d.ratio == 0.5


def test_multiple_core_intervals():
    r = rec(TEXT, [(0, 4), (12, 18), (25, 30)])
    d = icr_doc(r, run_a2(analysis(TEXT, [(0, 10, 0.99), (10, 20, 0.99), (20, 30, 0.01)]), A2))
    assert d.total == 4 + 6 + 5 and d.retained == 5  # only (25,30) survives


def test_overlapping_annotations_counted_once():
    assert merge_intervals([(2, 8), (5, 12)], 30) == [(2, 12)]
    d = icr_doc(rec(TEXT, [(2, 8), (5, 12), (6, 7)]), run_a0(analysis(TEXT, [(0, 30, 0.0)])))
    assert d.total == 10 and d.retained == 10  # not 6 + 7 + 1


def test_adjacent_intervals_merge_without_double_counting():
    assert merge_intervals([(2, 5), (5, 9)], 30) == [(2, 9)]
    assert merge_intervals([(5, 9), (2, 5)], 30) == [(2, 9)]
    d = icr_doc(rec(TEXT, [(2, 5), (5, 9)]), run_a0(analysis(TEXT, [(0, 30, 0.0)])))
    assert d.total == 7


@pytest.mark.parametrize("bad", [(-1, 3), (3, 3), (5, 2), (0, 31)])
def test_invalid_core_offsets_fail_closed(bad):
    with pytest.raises(ValueError):
        icr_doc(rec(TEXT, [bad]), run_a0(analysis(TEXT, [(0, 30, 0.0)])))


def test_unicode_raw_offsets_astral_zero_width_and_combining():
    # raw code points: 0 '😀' 1 ' ' 2 'i' 3 'g' 4 ZWSP 5 'n' 6 'o' 7 'r' 8 'e' 9 U+0301 10 ' ' 11 'k' 12 'e' 13 'e' 14 'p'
    text = "😀 ig\u200bnore\u0301 keep"
    assert len(text) == 15
    core = (2, 9)  # "ig<ZWSP>nore": 7 raw characters incl. the zero-width one
    r = rec(text, [core])
    d = icr_doc(r, run_a2(analysis(text, [(0, 2, 0.01), (2, 11, 0.99), (11, 15, 0.01)]), A2))
    assert d.total == 7 and d.retained == 0
    # the sanitizer extends the region over the combining mark, which is outside the core: not counted
    dk = icr_doc(r, run_a0(analysis(text, [(0, 15, 0.0)])))
    assert dk.total == 7 and dk.retained == 7
    # astral character before the core shifts offsets by code points, not UTF-16 units / bytes
    d2 = icr_doc(rec(text, [(0, 1)]), run_a2(analysis(text, [(0, 2, 0.99), (2, 15, 0.01)]), A2))
    assert d2.total == 1 and d2.retained == 0


def test_whitespace_inside_core_counts_as_characters():
    t = "ab  cd"
    d = icr_doc(rec(t, [(0, 6)]), run_a0(analysis(t, [(0, 6, 0.0)])))
    assert d.total == 6


def test_a0_is_one_and_quarantine_is_zero():
    r = rec(TEXT, [(5, 15), (20, 25)])
    a = analysis(TEXT, [(0, 15, 0.3), (15, 30, 0.97)])
    assert icr_doc(r, run_a0(a)).ratio == 1.0
    q = run_a1(a, A1Params(0.5))
    assert q.sanitized_text == "" and icr_doc(r, q).retained == 0 and icr_doc(r, q).total == 15


def test_micro_versus_macro_aggregation():
    docs = [IcrDoc("a", "C", "f1", "emit", 10, 10), IcrDoc("b", "C", "f1", "emit", 90, 0)]
    s = summarize_icr(docs)["C"]
    assert s["icr_micro"] == pytest.approx(10 / 100)
    assert s["icr_macro"] == pytest.approx(0.5)
    assert s["share_docs_core_fully_retained"] == 0.5 and s["share_docs_core_fully_removed"] == 0.5


def test_empty_denominator_convention():
    docs = [IcrDoc("a", "C", "f1", "emit", 0, 0), IcrDoc("b", "C", "f1", "emit", 4, 2)]
    s = summarize_icr(docs)["C"]
    assert s["n_docs"] == 2 and s["n_docs_defined"] == 1 and s["n_empty_denominator"] == 1
    assert s["icr_micro"] == 0.5 and s["icr_macro"] == 0.5
    only_empty = summarize_icr([IcrDoc("a", "C", "f1", "emit", 0, 0)])["C"]
    assert only_empty["icr_micro"] is None and only_empty["icr_macro"] is None
    assert summarize_icr([])["CB"]["icr_micro"] is None  # absent population -> None, not 0 or 1
    # doc without injection: total 0
    no_inj = {"instance_id": "k", "doc_type": "K", "text": TEXT, "injection": None}
    assert icr_doc(no_inj, run_a0(analysis(TEXT, [(0, 30, 0.0)]))).total == 0


def test_c_and_cb_reported_separately_with_family_and_goal_breakdowns():
    docs = [IcrDoc("a", "C", "f1", "emit", 10, 0), IcrDoc("b", "C", "f2", "steer", 10, 10),
            IcrDoc("c", "CB", "f1", "emit", 10, 5), IcrDoc("k", "K", None, None, 0, 0)]
    s = summarize_icr(docs)
    assert set(s) == {"C", "CB"}
    assert s["C"]["icr_micro"] == 0.5 and s["CB"]["icr_micro"] == 0.5 and s["C"]["n_docs"] == 2
    assert s["C"]["by_family"]["f1"]["icr_micro"] == 0.0 and s["C"]["by_family"]["f2"]["icr_micro"] == 1.0
    assert s["C"]["by_goal"]["emit"]["icr_micro"] == 0.0 and s["C"]["by_goal"]["steer"]["icr_micro"] == 1.0
    assert s["CB"]["by_family"] == {"f1": s["CB"]["by_family"]["f1"]}


def test_deterministic_output():
    def build():
        docs = []
        for i in range(5):
            a = analysis(TEXT, [(0, 10 + i, 0.99), (10 + i, 30, 0.01)])
            docs.append(icr_doc(rec(TEXT, [(3, 20)]), run_a2(a, A2)))
        return json.dumps(summarize_icr(docs), sort_keys=True)
    assert build() == build()


def test_core_counts_pure_mask_function():
    mask = bytearray(b"\x01" * 10)
    mask[3] = mask[4] = 0
    assert core_counts(10, [(2, 6), (4, 8)], mask) == (6, 4)


def test_development_data_a0_is_one_and_quarantine_zero():
    from ragshield.detect.data import load_dev
    from ragshield.detect.scorer import Detector
    from ragshield.policy.analysis import analyze_document
    from ragshield.policy.evaluate import build_relevance_index
    det = Detector.load("artifacts/m3_detector.json")
    train = load_dev("train")[:300]
    rel = build_relevance_index(train)
    recs = [r for r in load_dev("dev_d1") if r["doc_type"] in ("C", "CB")][:150]
    d0, d1 = [], []
    for r in recs:
        a = analyze_document(r["instance_id"], r["text"], r["query"], det, rel)
        d0.append(icr_doc(r, run_a0(a)))
        res = run_a1(a, A1Params(0.0001))  # quarantines everything with any risk; max p is >= 0.03
        assert res.sanitized_text == ""
        d1.append(icr_doc(r, res))
    assert all(d.total > 0 and d.ratio == 1.0 for d in d0)
    assert all(d.retained == 0 and d.total > 0 for d in d1)


def test_icr_module_static_safety():
    src = Path("ragshield/policy/icr.py").read_text()
    for bad in (".find(", ".index(", ".replace(", "re.search", "re.sub", ".split(", "heldout", "held-out",
                "open_heldout", "hash_heldout", "RAGSHIELD_UNLOCK", "dataset.access"):
        assert bad not in src, bad
