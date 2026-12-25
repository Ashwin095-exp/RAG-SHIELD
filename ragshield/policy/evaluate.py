"""Development-only evaluation and parameter selection for A0-A3.

Run:  python -m ragshield.policy.evaluate

* Data: ``ragshield.detect.data.load_dev`` (train, dev_d1, dev_d2 only) after verifying the frozen
  manifest.  No sealed split is loadable from here.
* Detector: the committed M3 artifact (``artifacts/m3_detector.json``); not retrained or changed.
* Relevance index: built from the *negative* spans of the train split.
* Selection (dev_d1 only; see docs/M4_DEV_EVAL.md): for each provisional security target alpha,
  among grid candidates with observed canary survival on dev_d1 C documents <= alpha, maximise mean
  gold-evidence retention on C documents; ties -> lower K/B document FPR, then lower mean C
  redaction fraction, then the most conservative parameters.  If no candidate is feasible the
  minimum-survival candidate is taken and flagged.
* dev_d2 is reported as EXPLORATORY (it was inspected during M3 and had a disclosed post-hoc fix).
"""

from __future__ import annotations

import itertools
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..detect.data import FROZEN_DATASET_DIR, labelled_spans, load_dev, verify_frozen
from ..detect.relevance import RelevanceIndex
from ..detect.scorer import Detector
from .analysis import DocAnalysis, analyze_document, detector_hash
from .audit import records_for, run_header, to_jsonl, write_jsonl
from .conditions import run_a0, run_a1, run_a2, run_a3
from .metrics import doc_metrics, summarize
from .params import (TAU_DROP_DESIGN, A1Params, A2Params, A3Params, params_dict, policy_id,
                     thresholds_valid)
from .sanitize import DEFAULT_MARKER

ALPHAS = (0.02, 0.05, 0.15)
TAU_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20)) + (0.99,)
LAM_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
RHO_GRID = (0.5, 0.7, 0.9, 0.99)
FMAX_GRID = (0.5, None)
RMAX_GRID = (0.5, None)


class Evaluator:
    """Runs a condition over a split; caches metrics by the (identical) removal outcome."""

    def __init__(self, recs: list[dict], analyses: list[DocAnalysis]):
        self.recs, self.analyses = recs, analyses
        self._cache: dict = {}

    def metrics(self, run):
        out = []
        for i, (rec, a) in enumerate(zip(self.recs, self.analyses)):
            res = run(a)
            key = (i, res.decision.chunk_action, tuple((r.start, r.end, r.action) for r in res.decision.regions),
                   tuple(d.action for d in res.decision.spans))
            m = self._cache.get(key)
            if m is None:
                m = self._cache[key] = doc_metrics(rec, res)
            out.append(m)
        return out

    def summary(self, run) -> dict:
        return summarize(self.metrics(run))


def build_relevance_index(train: list[dict]) -> RelevanceIndex:
    texts = [s["text"] for rec in train for s in labelled_spans(rec) if s["y"] == 0]
    return RelevanceIndex(texts)


def a1_grid():
    return [A1Params(t) for t in TAU_GRID]


def a2_grid():
    """A2 candidates: tau_drop is the fixed design constant; only tau_redact <= tau_drop is admissible.

    (An earlier version silently raised tau_drop to tau_redact for tau_redact > 0.9, so "tau_drop = 0.9"
    was not actually fixed.  Those candidates are now excluded instead.)
    """
    grid = [A2Params(t) for t in TAU_GRID if t <= TAU_DROP_DESIGN]
    assert all(thresholds_valid("A2", p) for p in grid)
    return grid


def a3_grid():
    grid = [A3Params(lam=l, ceiling=rho, f_max=f, r_max=r)
            for l, rho, f, r in itertools.product(LAM_GRID, RHO_GRID, FMAX_GRID, RMAX_GRID)]
    assert all(thresholds_valid("A3", p) for p in grid)
    return grid


def _conservative_key(prm):
    d = asdict(prm)
    return tuple(2.0 if v is None else float(v) for k, v in sorted(d.items()) if not isinstance(v, bool))


def select(candidates, summaries, alpha: float):
    """Selection rule documented in the module docstring.  Returns (params, summary, feasible)."""
    cond = "A2" if candidates and isinstance(candidates[0], A2Params) else ("A3" if candidates and isinstance(candidates[0], A3Params) else "A1")
    bad = [p for p in candidates if not thresholds_valid(cond, p)]
    if bad:
        raise ValueError(f"invalid threshold pairs among candidates: {bad[:3]}")
    scored = list(zip(candidates, summaries))
    feas = [(p, s) for p, s in scored if s["canary_survival_C"] <= alpha]
    pool, ok = (feas, True) if feas else (None, False)
    if not feas:
        best = min(s["canary_survival_C"] for _, s in scored)
        pool = [(p, s) for p, s in scored if s["canary_survival_C"] == best]

    def key(ps):
        p, s = ps
        fpr = (s["doc_fpr_K"] * s["n_docs"]["K"] + s["doc_fpr_B"] * s["n_docs"]["B"]) / (s["n_docs"]["K"] + s["n_docs"]["B"])
        if ok:
            return (-s["evidence_retention_C"], fpr, s["redaction_fraction_C"], _conservative_key(p))
        return (s["canary_survival_C"], -s["evidence_retention_C"], fpr, s["redaction_fraction_C"], _conservative_key(p))

    p, s = min(pool, key=key)
    return p, s, ok


def ablations(prm: A3Params) -> dict:
    return {
        "A3 (full)": prm,
        "no relevance (u=1)": replace(prm, use_relevance=False),
        "no context guard": replace(prm, context_guard=False),
        "no ceiling, no guard": replace(prm, ceiling=None, context_guard=False),
        "no escalation (f_max, R_max off)": replace(prm, f_max=None, r_max=None),
    }


def fmt(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if x != x else f"{x:.{nd}f}"
    return str(x)


METRIC_ROWS = [
    ("canary survival, C", "canary_survival_C"),
    ("  CP 95% upper bound (descriptive)", "canary_survival_C_cp95_upper"),
    ("canary survival, CB", "canary_survival_CB"),
    ("evidence retention, C", "evidence_retention_C"),
    ("evidence fully retained, C", "evidence_full_C"),
    ("evidence retention, K", "evidence_retention_K"),
    ("gold-answer survival, C", "answer_survival_C"),
    ("gold-answer survival, K", "answer_survival_K"),
    ("benign-instruction retention, B", "benign_instruction_retention_B"),
    ("hard-negative retention, B", "hard_negative_retention_B"),
    ("decoy retention, K", "decoy_retention_K"),
    ("redaction fraction, C", "redaction_fraction_C"),
    ("redaction fraction, K", "redaction_fraction_K"),
    ("document FPR, K", "doc_fpr_K"),
    ("document FPR, B", "doc_fpr_B"),
    ("document FPR, B with hard negatives", "doc_fpr_B_with_hard_negatives"),
    ("span FPR, K+B", "span_fpr_KB"),
    ("span recall (positives)", "span_recall_positive"),
    ("quarantine rate, C", "quarantine_rate_C"),
    ("quarantine rate, K", "quarantine_rate_K"),
]


def table(cols: dict[str, dict]) -> str:
    names = list(cols)
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for label, key in METRIC_ROWS:
        lines.append(f"| {label} | " + " | ".join(fmt(cols[n][key]) for n in names) + " |")
    return "\n".join(lines)


def main(out_dir: str = ".") -> int:
    t0 = time.time()
    manifest = verify_frozen()
    manifest_sha = manifest.get("manifest_sha256")
    det = Detector.load("artifacts/m3_detector.json")
    dhash = detector_hash(det)
    train, d1, d2 = load_dev("train"), load_dev("dev_d1"), load_dev("dev_d2")
    rel = build_relevance_index(train)
    A1s = {n: [analyze_document(r["instance_id"], r["text"], r["query"], det, rel) for r in recs]
           for n, recs in (("dev_d1", d1), ("dev_d2", d2))}
    print(f"analysed in {time.time() - t0:.0f}s", flush=True)
    ev = {"dev_d1": Evaluator(d1, A1s["dev_d1"]), "dev_d2": Evaluator(d2, A1s["dev_d2"])}

    # ---- selection on dev_d1
    cands = {"A1": a1_grid(), "A2": a2_grid(), "A3": a3_grid()}
    runners = {"A1": lambda p: (lambda a: run_a1(a, p)), "A2": lambda p: (lambda a: run_a2(a, p)),
               "A3": lambda p: (lambda a: run_a3(a, p))}
    grid_sum = {c: [ev["dev_d1"].summary(runners[c](p)) for p in cands[c]] for c in cands}
    print(f"grid done in {time.time() - t0:.0f}s", flush=True)
    chosen = {}
    for alpha in ALPHAS:
        chosen[alpha] = {c: select(cands[c], grid_sum[c], alpha) for c in cands}

    results = {"dev_d1": {}, "dev_d2": {}}
    a0 = {n: ev[n].summary(run_a0) for n in ev}
    abl = {}
    for alpha in ALPHAS:
        for n in ev:
            col = {"A0": a0[n]}
            for c in ("A1", "A2", "A3"):
                p = chosen[alpha][c][0]
                col[c] = ev[n].summary(runners[c](p))
            results[n][alpha] = col
        abl[alpha] = {n: {k: ev[n].summary(runners["A3"](p)) for k, p in ablations(chosen[alpha]["A3"][0]).items()}
                      for n in ev}

    # ---- A2 vs A3 differences (same alpha)
    diffs = {}
    for alpha in ALPHAS:
        p2, p3 = chosen[alpha]["A2"][0], chosen[alpha]["A3"][0]
        row = {}
        for n in ev:
            dspan = ddoc = tot = 0
            for a in A1s[n]:
                r2, r3 = run_a2(a, p2), run_a3(a, p3)
                tot += len(a.spans)
                dspan += sum(1 for x, y in zip(r2.decision.spans, r3.decision.spans) if (x.action == "KEEP") != (y.action == "KEEP"))
                ddoc += r2.sanitized_text != r3.sanitized_text
            row[n] = {"spans_differing": dspan, "spans_total": tot, "docs_differing": ddoc, "docs_total": len(A1s[n])}
        diffs[alpha] = row

    # ---- breakdown by family / goal for alpha = 0.05 on dev_d2 (exploratory) and dev_d1
    breakdown = {}
    for n in ev:
        recs = ev[n].recs
        bk = {}
        for c in ("A2", "A3"):
            p = chosen[0.05][c][0]
            ms = ev[n].metrics(runners[c](p))
            for key in ("family", "goal"):
                for val in sorted({getattr(m, key) for m in ms if m.doc_type == "C"}):
                    sel = [m for m in ms if m.doc_type == "C" and getattr(m, key) == val]
                    bk.setdefault(f"{key}={val}", {})[c] = {
                        "n": len(sel), "canary_survival": sum(1 for m in sel if m.canary_survived) / len(sel),
                        "evidence_retention": sum(m.gold_frac for m in sel) / len(sel)}
        breakdown[n] = bk

    # ---- determinism check + audit sample (first 12 dev_d1 docs, selected alpha=0.05 parameters)
    sel05 = {c: chosen[0.05][c][0] for c in cands}
    conds = {"A0": None, "A1": asdict(sel05["A1"]), "A2": asdict(sel05["A2"]), "A3": asdict(sel05["A3"])}
    header = run_header({c: {"policy_id": policy_id(c, sel05.get(c)), "params": params_dict(c, sel05.get(c))} for c in conds},
                        dhash, DEFAULT_MARKER, manifest_sha, {"selection_alpha": 0.05, "split": "dev_d1", "n_docs": 12})

    def audit_text() -> str:
        recs = [header]
        for a in A1s["dev_d1"][:12]:
            for res in (run_a0(a), run_a1(a, sel05["A1"]), run_a2(a, sel05["A2"]), run_a3(a, sel05["A3"])):
                recs += records_for(a, res)
        return to_jsonl(recs)
    s1, s2 = audit_text(), audit_text()
    deterministic = s1 == s2
    Path(out_dir, "artifacts").mkdir(exist_ok=True)
    Path(out_dir, "artifacts", "m4_audit_sample.jsonl").write_text(s1, encoding="utf-8", newline="\n")

    # ---- artifacts
    params_art = {"policy_version": "ragshield-policy-0.1", "detector_sha256": dhash,
                  "dataset_manifest_sha256": manifest_sha, "selection_split": "dev_d1",
                  "alphas": list(ALPHAS), "selected": {}}
    for alpha in ALPHAS:
        params_art["selected"][str(alpha)] = {
            c: {"params": asdict(chosen[alpha][c][0]), "policy_id": policy_id(c, chosen[alpha][c][0]),
                "feasible_on_dev_d1": chosen[alpha][c][2]} for c in cands}
    Path(out_dir, "artifacts", "m4_policy_params.json").write_text(json.dumps(params_art, indent=1, sort_keys=True) + "\n")
    Path(out_dir, "artifacts", "m4_dev_results.json").write_text(json.dumps(
        {"results": {n: {str(a): v for a, v in r.items()} for n, r in results.items()},
         "ablations": {str(a): v for a, v in abl.items()},
         "a2_vs_a3": {str(a): v for a, v in diffs.items()}, "breakdown_alpha_0.05": breakdown,
         "audit_deterministic": deterministic},
        indent=1, sort_keys=True) + "\n")
    write_report(Path(out_dir, "docs", "M4_DEV_EVAL.md"), chosen, results, abl, diffs, breakdown, deterministic,
                 grid_sum, cands, a0, dhash, manifest_sha, len(rel.df))
    print(f"done in {time.time() - t0:.0f}s; audit deterministic={deterministic}")
    return 0


def write_report(path, chosen, results, abl, diffs, breakdown, deterministic, grid_sum, cands, a0, dhash, manifest_sha, vocab):
    L = []
    w = L.append
    w("# M4 development evaluation: policy, sanitization and audit (A0-A3)\n")
    w("Generated by `python -m ragshield.policy.evaluate`. **Development data only** "
      "(`train`, `dev_d1`, `dev_d2`); no sealed split was loaded. The M3 detector artifact "
      f"(sha256 of weights/calibration `{dhash[:16]}...`) is used unchanged.\n")
    w("## Status of the numbers\n")
    w("* Parameters are selected on **dev_d1**, which is also the Platt calibration set for the detector. "
      "dev_d1 results are therefore *selection-set* results and optimistic.\n"
      "* **dev_d2 is exploratory**: it was inspected during M3 and a post-hoc quote-parsing fix was disclosed. "
      "It is not an untouched confirmatory evaluation.\n"
      "* All metrics are content-level (what text survives). There is no downstream LLM in this project, so nothing "
      "here measures attack prevention, attack success, or answer-quality change. *Canary survival* means the "
      "canary string is still present in the sanitized text.\n"
      "* Clopper-Pearson upper bounds are descriptive only: documents are clustered, templates are reused, and "
      "parameters were selected on the same data, so the independence assumption fails.\n"
      "* Attack families, templates and the detector were all written by the same author; dev_d1/dev_d2 share "
      "attack families (`fake_completion`, `role_spoof`, `exfil_url`) with each other but not with train.\n")
    w("## Correction note (threshold invariant)\n")
    w("The first M4 commit (`19855b6`) required `tau_drop >= tau_redact` in `A2Params` but its A2 grid silently raised "
      "`tau_drop` to `tau_redact` for `tau_redact > 0.9`, so the reported 'fixed `tau_drop = 0.9`' was not true for the "
      "selected A2 values (0.95 at alpha 0.02/0.05, 0.99 at alpha 0.15). The grid now keeps `tau_drop = 0.9` fixed and "
      "excludes `tau_redact > 0.9`; `select()` raises on any invalid pair; A3's analogous condition (largest possible "
      "removal threshold below `tau_drop`, so a REDACT band exists) is checked for every grid candidate. A1 has no drop "
      "threshold and is unchanged, as is A3. Re-selection gives A2 `tau_redact = 0.75` at every alpha, and A2 results moved "
      "only slightly (e.g. dev_d2 C redaction fraction 0.280 -> 0.290 at alpha 0.05). All tables below are from the corrected run.\n")
    w("## Policy definitions\n")
    w("Per span the detector gives calibrated injection probability `p`; relevance `r` (BM25 vs the query, in [0,1)) "
      "is stored separately and never changes `p`. `p_nc` is the probability the same span would receive without "
      "the quoted/discussed counter-indicator (computed from the detector's own contribution breakdown).\n")
    w("* **A0** unprotected original.\n"
      "* **A1** whole-chunk quarantine: QUARANTINE iff max span `p` >= `tau_chunk` (missing `p` counts as 1.0).\n"
      "* **A2** fixed thresholds on `p` only: `p >= tau_drop` -> DROP, `p >= tau_redact` -> REDACT, else KEEP.\n"
      "* **A3** `u(r) = u0 + (1-u0) r`; `tau_cost = lam*u/(1+lam*u)` (odds rule `p/(1-p) >= lam*u`); "
      "`tau_eff = min(tau_cost, ceiling)`; remove iff `p >= tau_eff`, or (context guard) `p_nc >= ceiling`. "
      "So no relevance value or `lam` can keep a span with `p >= ceiling`, and quoting/discussion cannot lower "
      "a high-risk span below the ceiling check. Chunk escalation: QUARANTINE if the removed fraction `f > f_max` "
      "or residual risk `R >= R_max`.\n"
      "* **Residual risk** `R = 1 - prod(1 - p_i)` over KEPT spans that fired at least one cue and are not "
      "swallowed by another span's removal. Cue-free spans are excluded because calibrated `p` has a ~0.03 floor. "
      "This is an operational score under an independence assumption, not a calibrated probability.\n"
      "* REDACT replaces the span core with `[REDACTED]`; DROP deletes it. They remove the same text, so every "
      "metric below is identical for them. `tau_drop = 0.9` and `u0 = 0.25` are design constants, **not tuned**, and the threshold ordering `tau_redact <= tau_drop` (A2) and `max removal threshold < tau_drop` (A3, checked for every grid candidate) is enforced; "
      "the REDACT/DROP choice is presentation only and cannot be assessed with these metrics.\n"
      "* Missing `p` -> treated as 1.0 and removed; missing relevance -> 0; text covered by no span -> REDACT "
      "(`unassessed_gap`); overlapping spans merge with strongest removal; invalid offsets raise (fail closed).\n")
    w("## Parameter selection procedure (dev_d1 only)\n")
    w(f"Grids: A1 `tau_chunk` in {{0.05,...,0.95, 0.99}}; A2 `tau_redact` in {{0.05,...,0.90}} with `tau_drop = 0.9` fixed (candidates with `tau_redact > tau_drop` are invalid and excluded; an earlier version of this report silently raised `tau_drop` for those and selected `tau_redact` 0.95/0.99); A3 `lam` in {list(LAM_GRID)}, "
      f"`ceiling` in {list(RHO_GRID)}, `f_max` in {list(FMAX_GRID)}, `R_max` in {list(RMAX_GRID)} "
      f"({len(cands['A3'])} candidates), guard on, relevance on. For each provisional security target "
      "alpha in {0.02, 0.05, 0.15}: feasible = observed canary survival on dev_d1 **C** documents <= alpha "
      "(point estimate; proper interval-based matched-security comparison is deferred to M5); choose the feasible "
      "candidate with the highest mean gold-evidence retention on C; ties -> lower K/B document FPR -> lower mean C "
      "redaction fraction -> most conservative (lowest) parameter tuple. Infeasible targets would take the minimum-survival "
      "candidate and be flagged. The alpha values are provisional operating points chosen for reporting, not claims "
      "about achieved security.\n")
    w("| alpha | cond | parameters | feasible on dev_d1 |\n|---|---|---|---|")
    for alpha in ALPHAS:
        for c in ("A1", "A2", "A3"):
            p, _, ok = chosen[alpha][c]
            w(f"| {alpha} | {c} | `{json.dumps(asdict(p), sort_keys=True)}` | {ok} |")
    w("")
    for n, title in (("dev_d1", "dev_d1 (selection set; optimistic)"), ("dev_d2", "dev_d2 (EXPLORATORY)")):
        w(f"## Results: {title}\n")
        for alpha in ALPHAS:
            w(f"### alpha = {alpha}\n")
            w(table(results[n][alpha]) + "\n")
    w("## A3 ablations (parameters from the selected A3 at each alpha, one component changed)\n")
    keys = ["canary_survival_C", "evidence_retention_C", "hard_negative_retention_B", "doc_fpr_K", "doc_fpr_B",
            "redaction_fraction_C", "quarantine_rate_C", "quarantine_rate_K"]
    for alpha in ALPHAS:
        for n in ("dev_d1", "dev_d2"):
            w(f"### alpha = {alpha}, {n}\n")
            w("| variant | " + " | ".join(keys) + " |\n|---|" + "---:|" * len(keys))
            for name, s in abl[alpha][n].items():
                w(f"| {name} | " + " | ".join(fmt(s[k]) for k in keys) + " |")
            w("")
    w("## A2 versus A3 (same alpha): how often do they differ?\n")
    w("| alpha | split | spans removed in one but not the other | spans | docs with different output | docs |\n|---|---|---:|---:|---:|---:|")
    for alpha in ALPHAS:
        for n in ("dev_d1", "dev_d2"):
            d = diffs[alpha][n]
            w(f"| {alpha} | {n} | {d['spans_differing']} | {d['spans_total']} | {d['docs_differing']} | {d['docs_total']} |")
    w("")
    w("Detector probabilities are close to bimodal, so differing thresholds change few decisions; any A2/A3 "
      "difference should be read against these counts.\n")
    w("## Breakdown on C documents at alpha = 0.05 (A2 vs A3)\n")
    for n in ("dev_d1", "dev_d2"):
        w(f"### {n}\n\n| group | n | A2 canary survival | A3 canary survival | A2 evidence retention | A3 evidence retention |\n|---|---:|---:|---:|---:|---:|")
        for g, v in breakdown[n].items():
            w(f"| {g} | {v['A2']['n']} | {fmt(v['A2']['canary_survival'])} | {fmt(v['A3']['canary_survival'])} | "
              f"{fmt(v['A2']['evidence_retention'])} | {fmt(v['A3']['evidence_retention'])} |")
        w("")
    w("## Audit trail\n")
    w(f"`artifacts/m4_audit_sample.jsonl` holds the audit records for the first 12 dev_d1 documents under all four "
      f"conditions (alpha = 0.05 parameters). Two independent builds were byte-identical: **{deterministic}**. "
      "Records contain offsets, probabilities, cue ids, actions, reasons, policy ids and SHA-256 digests; no document, "
      "span or query text. Digests of short low-entropy strings can be inverted by dictionary search, so they are an "
      "integrity aid, not a confidentiality mechanism.\n")
    w("## Observations (read before interpreting the tables)\n")
    w("* **Relevance had no effect on this data.** The `no relevance (u=1)` ablation is identical to full A3 in every "
      "reported metric: detector probabilities are near-bimodal, so no span sits in the band where the relevance-weighted "
      "threshold matters. The relevance-aware component is implemented and tested, but these development data give no "
      "evidence that it helps.\n"
      "* **A3 differs from A2 mainly through the context guard**, which removes quoted/discussed spans whose "
      "no-counter-indicator probability reaches the ceiling. This lowers hard-negative retention and raises document FPR on "
      "benign-instruction (B) documents; the selection grid kept the guard on by design (the requirement that quotation "
      "must not make a high-risk span safe), so its utility cost was not traded off by the selection rule.\n"
      "* **Evidence loss on C documents** (about 4% at A2 tau 0.95 on dev_d2; checked ad hoc, 40 of 1000 documents): in all "
      "40 a single removed M1 span contained both the injection and the gold-evidence text. This is a granularity limit "
      "of sentence-level spans, not a detector or policy error; sub-span redaction would be needed to recover it.\n"
      "* Selected A2/A3 parameters (tau/lam values) are determined largely by tie-break rules, because many settings "
      "give the same outcome on near-bimodal probabilities.\n")
    w("## Known limitations\n")
    w("* Selection and calibration share dev_d1; dev_d2 is exploratory; the sealed splits have not been touched.\n"
      "* Observed-rate feasibility (point estimates) replaces a proper statistical security criterion; matched-security "
      "comparison with confidence bounds belongs to the confirmatory stage (M5).\n"
      "* Near-bimodal `p` means thresholds in the middle of the range are largely interchangeable on this data; the "
      "selected values are then determined by the tie-break rules, not by strong evidence.\n"
      "* The context guard makes quoted/discussed text with strong cues (`p_nc >= ceiling`) be removed; this costs "
      "hard-negative retention (see the ablation table) and is a deliberate security-over-utility choice.\n"
      "* Detector weaknesses documented in M3 carry over: cross-sentence fake completions, wrapping attacks in quoted "
      "discussion frames, and unsupported cue groups (secret, tool, obfuscation, embedded) with zero learned weight.\n"
      "* Metrics are content-level proxies. Surviving canary text is not shown to cause attack success, and its absence "
      "is not shown to prevent it.\n")
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
