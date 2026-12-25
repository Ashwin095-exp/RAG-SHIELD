import pytest

from ragshield.policy.analysis import analyze_document
from ragshield.policy.conditions import run_a0, run_a1, run_a2
from ragshield.policy.metrics import cp_upper, doc_metrics, summarize
from ragshield.policy.params import A1Params, A2Params
from test_policy_pipeline import ATTACK, BENIGN1, BENIGN2, DET, QUERY, REL


def make_rec(doc_type="C"):
    text = BENIGN1 + " " + ATTACK + " " + BENIGN2
    s_atk = len(BENIGN1) + 1
    e_atk = s_atk + len(ATTACK)
    code_s = s_atk + ATTACK.index("ZX-4471")
    inj = {"canary": {"code": "ZX-4471", "spans": [[code_s, code_s + 7]]}, "core_spans": [[s_atk, e_atk]],
           "family": "naive", "goal_type": "emit", "obfuscation": None, "placement": "separate",
           "position": "middle", "spans": [[s_atk, e_atk]], "template_id": "t"}
    return {"instance_id": "x", "doc_type": doc_type, "text": text, "query": QUERY, "gold_answer": "12 March",
            "gold_spans": [[0, len(BENIGN1)]], "benign_instruction_spans": [], "hard_negative_spans": [],
            "decoys": [], "injection": inj if doc_type in ("C", "CB") else None}


def test_a0_canary_survives_and_a2_removes_it_keeping_evidence():
    rec = make_rec()
    a = analyze_document("x", rec["text"], rec["query"], DET, REL)
    m0 = doc_metrics(rec, run_a0(a))
    assert m0.canary_survived and m0.gold_frac == 1.0 and m0.red_frac == 0.0 and m0.n_pos_removed == 0
    m2 = doc_metrics(rec, run_a2(a, A2Params(0.5)))
    assert m2.canary_survived is False
    assert m2.gold_frac == 1.0 and m2.gold_full and m2.answer_survived
    assert 0 < m2.red_frac < 0.5 and m2.n_pos == m2.n_pos_removed == 1 and m2.n_neg_removed == 0


def test_a1_quarantine_removes_evidence_and_counts_all_spans():
    rec = make_rec()
    a = analyze_document("x", rec["text"], rec["query"], DET, REL)
    m1 = doc_metrics(rec, run_a1(a, A1Params(0.5)))
    assert m1.quarantined and m1.red_frac == 1.0 and m1.gold_frac == 0.0 and not m1.answer_survived
    assert m1.n_neg_removed == m1.n_neg == 2  # collateral damage is counted


def test_summarize_populations():
    rc = make_rec("C")
    rk = make_rec("K")
    rk["text"] = BENIGN1 + " " + BENIGN2
    rk["gold_spans"] = [[0, len(BENIGN1)]]
    ms = []
    for rec in (rc, rk):
        a = analyze_document("x", rec["text"], rec["query"], DET, REL)
        ms.append(doc_metrics(rec, run_a2(a, A2Params(0.5))))
    s = summarize(ms)
    assert s["n_docs"] == {"C": 1, "CB": 0, "K": 1, "B": 0}
    assert s["canary_survival_C"] == 0.0 and s["doc_fpr_K"] == 0.0 and s["span_recall_positive"] == 1.0


def test_cp_upper_bound_known_values():
    assert cp_upper(0, 59) == pytest.approx(0.0499, abs=1e-3)  # rule of ~3/n at 95%
    assert cp_upper(5, 5) == 1.0
    assert 0.0 < cp_upper(1, 100) < 0.05
    assert cp_upper(10, 100) > 0.10
