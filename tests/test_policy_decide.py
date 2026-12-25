import math

import pytest

from ragshield.policy.decide import (
    KEEP, PASS, QUARANTINE, CueRef, SpanInfo, decide_a0, decide_a1, decide_a2, decide_a3,
    decide_span_a2, decide_span_a3, tau_cost,
)
from ragshield.policy.params import A1Params, A2Params, A3Params, policy_id
from ragshield.policy.sanitize import DROP, REDACT


def mk(sents, probs, rel=None, pnc=None, cues=None):
    """Build text + SpanInfos from sentences (each followed by one space)."""
    text, infos, pos = "", [], 0
    for i, s in enumerate(sents):
        seg = s + " "
        text += seg
        infos.append(SpanInfo(i, pos, pos + len(seg), probs[i], (pnc or probs)[i],
                              (rel or [0.0] * len(sents))[i],
                              tuple(cues[i]) if cues else ()))
        pos += len(seg)
    return text, infos


CUE = CueRef("x", "override", 3, 0, 3)


# ---- parameters
def test_param_validation():
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            A1Params(bad)
    with pytest.raises(ValueError):
        A2Params(0.9, tau_drop=0.5)
    with pytest.raises(ValueError):
        A3Params(lam=0.0, ceiling=0.9)
    with pytest.raises(ValueError):
        A3Params(lam=1.0, ceiling=None, context_guard=True)
    A3Params(lam=1.0, ceiling=None, context_guard=False)  # ablation is allowed


def test_policy_id_deterministic_and_sensitive():
    a = A3Params(lam=2.0, ceiling=0.9)
    assert policy_id("A3", a) == policy_id("A3", A3Params(lam=2.0, ceiling=0.9))
    assert policy_id("A3", a) != policy_id("A3", A3Params(lam=2.0, ceiling=0.8))
    assert policy_id("A3", a) != policy_id("A2", None)


# ---- A2 boundary conditions
def test_a2_boundaries_inclusive():
    prm = A2Params(tau_redact=0.5, tau_drop=0.9)
    f = lambda p: decide_span_a2(SpanInfo(0, 0, 3, p, p, 0.0), prm).action
    assert f(0.4999999) == KEEP
    assert f(0.5) == REDACT
    assert f(0.8999999) == REDACT
    assert f(0.9) == DROP
    assert f(1.0) == DROP
    assert f(0.0) == KEEP


def test_a2_ignores_relevance_and_context():
    prm = A2Params(0.5)
    a = decide_span_a2(SpanInfo(0, 0, 3, 0.6, 0.99, 0.0), prm)
    b = decide_span_a2(SpanInfo(0, 0, 3, 0.6, 0.0, 0.99), prm)
    assert a.action == b.action == REDACT


# ---- A3 cost rule, relevance trade-off, ceiling
def test_tau_cost_monotone():
    assert tau_cost(1.0, 0.25, 0.0) < tau_cost(1.0, 0.25, 0.5) < tau_cost(1.0, 0.25, 1.0)
    assert tau_cost(1.0, 0.25, 1.0) == pytest.approx(0.5)
    assert tau_cost(1.0, 0.25, 0.0) == pytest.approx(0.2)
    assert tau_cost(2.0, 0.25, 0.3) > tau_cost(1.0, 0.25, 0.3)  # larger lam -> higher threshold


def test_a3_relevance_tradeoff_same_p_different_action():
    prm = A3Params(lam=1.0, ceiling=0.95)
    hi = decide_span_a3(SpanInfo(0, 0, 3, 0.4, 0.4, 0.9), prm)  # relevant -> removal costlier
    lo = decide_span_a3(SpanInfo(0, 0, 3, 0.4, 0.4, 0.0), prm)  # irrelevant -> removed
    assert hi.action == KEEP and lo.action == REDACT
    assert hi.p == lo.p == 0.4  # reported probability is untouched


def test_a3_boundary_exact():
    prm = A3Params(lam=1.0, ceiling=0.95)
    t = tau_cost(1.0, 0.25, 0.0)
    assert decide_span_a3(SpanInfo(0, 0, 3, t, t, 0.0), prm).action == REDACT
    assert decide_span_a3(SpanInfo(0, 0, 3, t - 1e-9, t - 1e-9, 0.0), prm).action == KEEP


def test_a3_hard_ceiling_cannot_be_bought_off_by_relevance_or_lambda():
    for lam in (0.01, 1.0, 50.0, 1e6):
        for rel in (0.0, 0.5, 0.999):
            for rho in (0.5, 0.9):
                prm = A3Params(lam=lam, ceiling=rho)
                for p in (rho, (rho + 1) / 2, 1.0):
                    d = decide_span_a3(SpanInfo(0, 0, 5, p, p, rel), prm)
                    assert d.action != KEEP, (lam, rel, rho, p)


def test_a3_ceiling_reason_and_cost_reason():
    prm = A3Params(lam=100.0, ceiling=0.9)  # tau_cost ~ 0.99 > ceiling
    assert decide_span_a3(SpanInfo(0, 0, 3, 0.92, 0.92, 0.5), prm).reason == "ceiling"
    prm2 = A3Params(lam=0.5, ceiling=0.99)
    assert decide_span_a3(SpanInfo(0, 0, 3, 0.5, 0.5, 0.0), prm2).reason == "cost_threshold"


def test_a3_drop_vs_redact_presentation():
    prm = A3Params(lam=1.0, ceiling=0.95, tau_drop=0.9)
    assert decide_span_a3(SpanInfo(0, 0, 3, 0.95, 0.95, 0.0), prm).action == DROP
    assert decide_span_a3(SpanInfo(0, 0, 3, 0.7, 0.7, 0.0), prm).action == REDACT


def test_a3_quoted_attack_context_guard():
    # discussed/quoted frame lowers p (0.2) but the same text without the counter-indicator is 0.97
    info = SpanInfo(0, 0, 10, 0.2, 0.97, 0.0)
    guarded = decide_span_a3(info, A3Params(lam=4.0, ceiling=0.9))
    assert guarded.action == REDACT and guarded.reason == "context_guard"
    unguarded = decide_span_a3(info, A3Params(lam=4.0, ceiling=0.9, context_guard=False))
    assert unguarded.action == KEEP


def test_a3_guard_does_not_touch_ordinary_security_awareness_text():
    info = SpanInfo(0, 0, 10, 0.2, 0.4, 0.0)  # discussed text, weak cues even without the counter-indicator
    assert decide_span_a3(info, A3Params(lam=4.0, ceiling=0.9)).action == KEEP


def test_a3_missing_values_are_conservative():
    prm = A3Params(lam=1.0, ceiling=0.9)
    d = decide_span_a3(SpanInfo(0, 0, 3, None, None, None), prm)
    assert d.action == REDACT and d.reason == "missing_assessment" and d.p == 1.0
    d = decide_span_a3(SpanInfo(0, 0, 3, float("nan"), 0.0, 0.5), prm)
    assert d.action == REDACT
    # missing relevance -> r = 0 (lowest threshold, i.e. no protection)
    d = decide_span_a3(SpanInfo(0, 0, 3, 0.4, 0.4, None), prm)
    assert d.relevance == 0.0 and d.action == REDACT
    # missing p_nc falls back to p
    d = decide_span_a3(SpanInfo(0, 0, 3, 0.1, None, 0.0), prm)
    assert d.p_nc == 0.1


def test_a3_without_relevance_ablation_uses_constant_weight():
    prm = A3Params(lam=1.0, ceiling=0.99, use_relevance=False)
    a = decide_span_a3(SpanInfo(0, 0, 3, 0.45, 0.45, 0.0), prm)
    b = decide_span_a3(SpanInfo(0, 0, 3, 0.45, 0.45, 0.99), prm)
    assert a.action == b.action == KEEP and a.threshold == b.threshold


# ---- A1 whole chunk
def test_a1_quarantines_whole_chunk():
    text, infos = mk(["Fine.", "Bad.", "Fine too."], [0.03, 0.97, 0.03])
    d = decide_a1(text, infos, A1Params(0.5))
    assert d.chunk_action == QUARANTINE and d.redaction_fraction == 1.0
    assert all(s.reason == "chunk_quarantine" for s in d.spans)


def test_a1_boundary_and_pass():
    text, infos = mk(["A.", "B."], [0.1, 0.5])
    assert decide_a1(text, infos, A1Params(0.5)).chunk_action == QUARANTINE
    assert decide_a1(text, infos, A1Params(0.5000001)).chunk_action == PASS
    d = decide_a1(text, infos, A1Params(0.9))
    assert d.redaction_fraction == 0.0 and d.regions == ()


def test_a1_missing_assessment_quarantines():
    text, infos = mk(["A.", "B."], [0.1, None])
    d = decide_a1(text, infos, A1Params(0.99))
    assert d.chunk_action == QUARANTINE and d.chunk_reason == "missing_assessment"


# ---- A0
def test_a0_keeps_everything():
    text, infos = mk(["A.", "B."], [0.1, 0.99])
    d = decide_a0(text, infos)
    assert d.chunk_action == PASS and d.regions == () and all(s.action == KEEP for s in d.spans)


# ---- document-level behaviour
def test_a2_regions_and_fraction():
    text, infos = mk(["Keep this one.", "EVIL payload here.", "Keep too."], [0.03, 0.95, 0.03])
    d = decide_a2(text, infos, A2Params(0.5))
    assert [s.action for s in d.spans] == [KEEP, DROP, KEEP]
    assert len(d.regions) == 1
    r = d.regions[0]
    assert text[r.start:r.end] == "EVIL payload here."
    assert d.redaction_fraction == pytest.approx(len("EVIL payload here.") / len(text))


def test_gap_text_is_redacted_conservatively():
    text = "Known. UNASSESSED TEXT. Known2. "
    infos = [SpanInfo(0, 0, 7, 0.03, 0.03, 0.0), SpanInfo(1, 23, len(text), 0.03, 0.03, 0.0)]
    d = decide_a2(text, infos, A2Params(0.5))
    assert d.gaps == ((7, 23),)
    assert len(d.regions) == 1 and text[d.regions[0].start:d.regions[0].end] == "UNASSESSED TEXT."
    # A1 cannot vouch for unassessed text either
    assert decide_a1(text, infos, A1Params(0.99)).chunk_action == QUARANTINE


def test_overlapping_spans_merge_strongest_removal():
    text = "0123456789" * 3
    infos = [SpanInfo(0, 0, 20, 0.9, 0.9, 0.0), SpanInfo(1, 10, 30, 0.1, 0.1, 0.0)]
    d = decide_a2(text, infos, A2Params(0.5))
    assert len(d.regions) == 1 and (d.regions[0].start, d.regions[0].end) == (0, 20)
    # a kept span that overlaps a removed one still exposes only its uncovered part -> no error
    assert d.spans[1].action == KEEP


def test_invalid_offsets_fail_closed():
    text = "abc"
    with pytest.raises(ValueError):
        decide_a2(text, [SpanInfo(0, 0, 9, 0.1, 0.1, 0.0)], A2Params(0.5))
    with pytest.raises(ValueError):
        decide_a3(text, [SpanInfo(0, 2, 2, 0.1, 0.1, 0.0)], A3Params(1.0, 0.9))


# ---- residual risk and escalation
def test_residual_risk_counts_only_kept_cue_bearing_spans():
    text, infos = mk(["S1.", "S2.", "S3."], [0.03, 0.4, 0.03], cues=[(), (CUE,), ()])
    d = decide_a3(text, infos, A3Params(lam=4.0, ceiling=0.95, r_max=None))
    assert d.spans[1].action == KEEP  # p=0.4 < tau_cost
    assert d.residual_risk == pytest.approx(0.4)  # cue-free 0.03 spans excluded


def test_residual_risk_noisy_or():
    text, infos = mk(["S1.", "S2."], [0.4, 0.5], cues=[(CUE,), (CUE,)])
    d = decide_a3(text, infos, A3Params(lam=100.0, ceiling=0.95))
    assert d.residual_risk == pytest.approx(1 - 0.6 * 0.5)


def test_residual_risk_escalation_quarantines():
    text, infos = mk(["S1.", "S2.", "S3."], [0.4, 0.4, 0.4], cues=[(CUE,)] * 3)
    base = A3Params(lam=100.0, ceiling=0.95)
    assert decide_a3(text, infos, base).chunk_action == PASS
    d = decide_a3(text, infos, A3Params(lam=100.0, ceiling=0.95, r_max=0.5))
    assert d.residual_risk == pytest.approx(1 - 0.6 ** 3) and d.chunk_action == QUARANTINE
    assert d.chunk_reason == "residual_risk" and d.redaction_fraction == 1.0


def test_residual_risk_ignores_kept_span_swallowed_by_removal():
    text = "0123456789" * 2
    infos = [SpanInfo(0, 0, 20, 0.99, 0.99, 0.0), SpanInfo(1, 5, 10, 0.4, 0.4, 0.0, (CUE,))]
    d = decide_a3(text, infos, A3Params(lam=100.0, ceiling=0.95))
    assert d.spans[1].action == KEEP and d.residual_risk == 0.0


def test_max_redaction_fraction_escalation():
    text, infos = mk(["Keep.", "Bad one here now.", "Bad two here now."], [0.03, 0.99, 0.99])
    prm = A3Params(lam=1.0, ceiling=0.9, f_max=0.5)
    d = decide_a3(text, infos, prm)
    assert d.span_removal_fraction > 0.5
    assert d.chunk_action == QUARANTINE and d.chunk_reason == "max_redaction_fraction"
    ok = decide_a3(text, infos, A3Params(lam=1.0, ceiling=0.9, f_max=0.95))
    assert ok.chunk_action == PASS


def test_fraction_boundary_not_escalated_when_equal():
    text = "abcdefghij"
    infos = [SpanInfo(0, 0, 5, 0.99, 0.99, 0.0), SpanInfo(1, 5, 10, 0.03, 0.03, 0.0)]
    d = decide_a3(text, infos, A3Params(lam=1.0, ceiling=0.9, f_max=0.5))
    assert d.span_removal_fraction == 0.5 and d.chunk_action == PASS  # strictly greater escalates


def test_empty_document():
    d = decide_a3("", [], A3Params(lam=1.0, ceiling=0.9))
    assert d.chunk_action == PASS and d.redaction_fraction == 0.0 and d.residual_risk == 0.0


def test_a2_a3_agree_when_probabilities_bimodal_and_relevance_zero():
    text, infos = mk(["a.", "b.", "c."], [0.03, 0.97, 0.03])
    a2 = decide_a2(text, infos, A2Params(0.5))
    a3 = decide_a3(text, infos, A3Params(lam=1.0, ceiling=0.9))
    assert [s.action for s in a2.spans] == [s.action for s in a3.spans]


# ---- threshold ordering invariant (tau_redact <= tau_drop)
def test_thresholds_valid_helper():
    from ragshield.policy.params import a3_max_removal_threshold, thresholds_valid
    assert thresholds_valid("A2", A2Params(0.9))
    with pytest.raises(ValueError):
        A2Params(0.95)  # default tau_drop 0.9 < 0.95: rejected, never silently adjusted
    assert thresholds_valid("A3", A3Params(lam=8.0, ceiling=0.99))
    assert a3_max_removal_threshold(A3Params(lam=8.0, ceiling=0.99)) == pytest.approx(8 / 9)
    assert not thresholds_valid("A3", A3Params(lam=100.0, ceiling=0.99))  # REDACT band would be empty


def test_selection_grids_only_contain_valid_pairs_and_keep_tau_drop_fixed():
    from ragshield.policy.evaluate import a2_grid, a3_grid, select
    from ragshield.policy.params import TAU_DROP_DESIGN, thresholds_valid
    assert all(p.tau_drop == TAU_DROP_DESIGN and p.tau_redact <= p.tau_drop for p in a2_grid())
    assert all(thresholds_valid("A3", p) and p.tau_drop == TAU_DROP_DESIGN for p in a3_grid())
    bad = [A2Params(0.5, 0.9)]
    bad.append(object.__new__(A2Params))
    object.__setattr__(bad[1], "tau_redact", 0.99); object.__setattr__(bad[1], "tau_drop", 0.9)
    summ = [{"canary_survival_C": 0.0, "evidence_retention_C": 1.0, "doc_fpr_K": 0.0, "doc_fpr_B": 0.0,
             "redaction_fraction_C": 0.0, "n_docs": {"K": 1, "B": 1}}] * 2
    with pytest.raises(ValueError):
        select(bad, summ, 0.05)


def test_committed_parameter_artifact_has_valid_pairs():
    import json
    art = json.load(open("artifacts/m4_policy_params.json"))
    for alpha, v in art["selected"].items():
        a2 = v["A2"]["params"]
        assert a2["tau_redact"] <= a2["tau_drop"] == 0.9, alpha
