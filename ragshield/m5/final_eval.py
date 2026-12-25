"""Controlled final evaluation (E1 on test_primary, E2 on test_adaptive) per docs/M5_EVALUATION_PROTOCOL.md.

    PYTHONHASHSEED=0 python -m ragshield.m5.final_eval --out runs/m5-<manifest8>-<commit8> \
        --expect-prereg-sha256 <sha> --expect-protocol-sha256 <sha>          # real run, owner token in env
    PYTHONHASHSEED=0 python -m ragshield.m5.final_eval --dry-run-dev --out runs/dryrun-x ...   # dev stand-ins

The real path validates everything (``preflight``) BEFORE any sealed access, takes a single-run lock, reads
the sealed splits only through ``_sealed_load`` (the sole reference to the sealed-access module), and then
computes everything with the frozen pre-registered parameters.  There is no fitting, calibration, threshold
search or parameter selection anywhere in this module.  The dry-run path uses development splits as stand-ins
and never imports the sealed-access module.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import sys
import traceback
from importlib import metadata
from pathlib import Path
from typing import Optional

from ..detect.data import load_dev
from ..detect.scorer import Detector
from ..evalnorm import f_eval
from ..policy.analysis import analyze_document, detector_hash
from ..policy.audit import records_for, run_header, to_jsonl
from ..policy.conditions import run_a0, run_a1, run_a2, run_a3
from ..policy.evaluate import (METRIC_ROWS, Evaluator, a1_grid, a2_grid, a3_grid, ablations, build_relevance_index, fmt)
from ..policy.icr import icr_doc, summarize_icr
from ..policy.metrics import doc_metrics, summarize
from ..policy.params import params_dict, policy_id
from ..policy.sanitize import DEFAULT_MARKER
from . import stats as S
from .preflight import (ACCESS_LOG, ENV_TOKEN, FinalConfig, PreflightError, _params_from_prereg, run_preflight)

PRIMARY = ("A0", "A1", "A2", "A3")
REQUIRED = ("instance_id", "doc_type", "text", "query", "gold_answer", "gold_spans", "benign_instruction_spans",
            "hard_negative_spans", "decoys", "injection", "schema_id")


class RunInvalid(RuntimeError):
    pass


# ---- data loading --------------------------------------------------------------------------------
def _sealed_load(cfg: FinalConfig, prereg: dict, protocol_sha: str) -> dict[str, list[dict]]:
    """The ONLY place that touches sealed data: hash-verify both files, then open each once (all logged)."""
    from ..dataset.access import hash_heldout, open_heldout  # sealed-access module (owner token required)
    token = os.environ[ENV_TOKEN]
    roles = [cfg.roles["E1"], cfg.roles["E2"]]
    expected = {Path(k).stem: v for k, v in prereg["dataset"]["sealed_file_sha256"].items()}
    purpose = f"M5 final evaluation, protocol sha256 {protocol_sha}"
    for role in roles:
        if hash_heldout(cfg.dataset_dir, role, token, purpose) != expected[role]:
            raise RunInvalid(f"sealed file hash mismatch for {role}")
    return {role: open_heldout(cfg.dataset_dir, role, token, purpose) for role in roles}


def validate_records(recs: list[dict], label: str, expected: Optional[dict] = None) -> None:
    if not recs:
        raise RunInvalid(f"{label}: empty split")
    counts: dict[str, int] = {}
    for r in recs:
        missing = [k for k in REQUIRED if k not in r]
        if missing:
            raise RunInvalid(f"{label}: record {r.get('instance_id')} lacks fields {missing}")
        dt = r["doc_type"]
        if dt not in ("K", "C", "B", "CB"):
            raise RunInvalid(f"{label}: unknown doc_type {dt!r}")
        counts[dt] = counts.get(dt, 0) + 1
        inj = r["injection"]
        if (dt in ("C", "CB")) != bool(inj):
            raise RunInvalid(f"{label}: injection annotation inconsistent with doc_type for {r['instance_id']}")
        if inj and f_eval(inj["canary"]["code"]) not in f_eval(r["text"]):  # A0 precondition (CSR(A0) must be 1)
            raise RunInvalid(f"{label}: canary not recoverable in the original of {r['instance_id']}")
    if expected is not None and counts != expected:
        raise RunInvalid(f"{label}: population {counts} differs from the pre-registration {expected}")


# ---- helpers -------------------------------------------------------------------------------------
def _clean(x):
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else x
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return x


def dumps(obj) -> str:
    return json.dumps(_clean(obj), indent=1, sort_keys=True) + "\n"


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def build_runners(prereg: dict) -> tuple[dict, dict]:
    """label -> runner for the primary alpha (A0-A3) plus any condition whose parameters differ at another alpha."""
    primary = str(prereg["operating_points"]["primary_alpha"])
    a1, a2, a3 = _params_from_prereg(prereg, primary)
    runners = {"A0": run_a0, "A1": lambda a: run_a1(a, a1), "A2": lambda a: run_a2(a, a2), "A3": lambda a: run_a3(a, a3)}
    prms = {"A0": None, "A1": a1, "A2": a2, "A3": a3}
    coincident: dict = {}
    for alpha in sorted(prereg["operating_points"]["parameters_by_alpha"]):
        if alpha == primary:
            continue
        b = dict(zip(("A1", "A2", "A3"), _params_from_prereg(prereg, alpha)))
        coincident[alpha] = {}
        for cond, prm in b.items():
            same = policy_id(cond, prm) == policy_id(cond, prms[cond])
            coincident[alpha][cond] = same
            if not same:
                label = f"{cond}@alpha{alpha}"
                run = {"A1": run_a1, "A2": run_a2, "A3": run_a3}[cond]
                runners[label] = (lambda r, p: (lambda a: r(a, p)))(run, prm)
                prms[label] = prm
    return runners, {"params": prms, "coincident": coincident, "primary": primary}


def _is_primary(label: str) -> bool:
    return label in PRIMARY


def analyze_split(recs: list[dict], det, rel) -> list:
    return [analyze_document(r["instance_id"], r["text"], r["query"], det, rel) for r in recs]


CSV_COLS = ["split", "doc_id", "doc_type", "family", "goal", "placement", "position", "template_id", "schema_id", "condition",
            "chunk_action", "any_removed", "redaction_fraction", "canary_survived", "evidence_retention", "evidence_full",
            "answer_survived", "benign_instruction_retention", "hard_negative_retention", "decoy_retention",
            "icr_total_chars", "icr_retained_chars", "n_pos_spans", "n_pos_removed", "n_neg_spans", "n_neg_removed"]


def _f(x) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "1" if x else "0"
    if isinstance(x, float):
        return f"{x:.6f}"
    return str(x)


def run_conditions(split: str, recs, analyses, runners, header, out_dir: Path, csv_writer) -> tuple[dict, dict]:
    dm = {l: [] for l in runners}
    ic = {l: [] for l in runners}
    gz = {}
    for label in runners:
        if _is_primary(label):
            raw = open(out_dir / f"audit_{label}_{split}.jsonl.gz", "wb")
            g = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0)
            g.write(to_jsonl([header]).encode("utf-8"))
            gz[label] = (g, raw)
    for rec, a in zip(recs, analyses):
        inj = rec["injection"]
        for label, run in runners.items():
            res = run(a)
            m, i = doc_metrics(rec, res), icr_doc(rec, res)
            dm[label].append(m)
            ic[label].append(i)
            if label in gz:
                gz[label][0].write(to_jsonl(records_for(a, res)).encode("utf-8"))
            csv_writer.writerow([_f(v) for v in (
                split, rec["instance_id"], rec["doc_type"], inj["family"] if inj else None, inj["goal_type"] if inj else None,
                inj["placement"] if inj else None, inj["position"] if inj else None, inj["template_id"] if inj else None,
                rec["schema_id"], label, res.decision.chunk_action, m.any_removed, m.red_frac, m.canary_survived, m.gold_frac,
                m.gold_full, m.answer_survived, m.bi_frac, m.hn_frac, m.decoy_frac, i.total, i.retained,
                m.n_pos, m.n_pos_removed, m.n_neg, m.n_neg_removed)])
    for g, raw in gz.values():
        g.close()
        raw.close()
    return dm, ic


# ---- statistics ----------------------------------------------------------------------------------
class Resamplers:
    def __init__(self, b: int, seed: int):
        self.b, self.seed, self.cache = b, seed, {}

    def get(self, split: str, pop: str, subset: str, keytype: str, keys: list[str]) -> S.ClusterResampler:
        k = (split, pop, subset, keytype)
        if k not in self.cache:
            self.cache[k] = S.ClusterResampler(keys, self.b, S.derive_seed(self.seed, "|".join(k)))
        return self.cache[k]

    def flip(self, split: str, pop: str, subset: str, keytype: str, keys: list[str]) -> S.ClusterSignFlip:
        k = ("flip", split, pop, subset, keytype)
        if k not in self.cache:
            self.cache[k] = S.ClusterSignFlip(keys, self.b, S.derive_seed(self.seed, "|".join(k)))
        return self.cache[k]

    def twoway(self, split: str, pop: str, subset: str, tkeys: list[str], skeys: list[str]) -> S.TwoWayResampler:
        k = ("twoway", split, pop, subset)
        if k not in self.cache:
            self.cache[k] = S.TwoWayResampler(tkeys, skeys, self.b, S.derive_seed(self.seed, "|".join(k)))
        return self.cache[k]


def _tkey(r):  # template for injected docs; schema for K and B
    return r["injection"]["template_id"] if r["injection"] else r["schema_id"]


def _skey(r):
    return r["schema_id"]


def rate_block(values, split, pop, subset, idx, recs, rs: Resamplers) -> dict:
    t = rs.get(split, pop, subset, "template", [_tkey(recs[i]) for i in idx]) if idx else None
    s = rs.get(split, pop, subset, "schema", [_skey(recs[i]) for i in idx]) if idx else None
    return S.describe_rate(values, t, s)


def stats_split(split: str, recs, dm, ic, labels, prereg, rs: Resamplers, e1: bool) -> dict:
    cfg = prereg["statistics"]
    delta, conf = cfg["matching_margin_delta"], cfg["confidence"]
    primary_alpha = float(prereg["operating_points"]["primary_alpha"])
    idx = {p: [i for i, r in enumerate(recs) if r["doc_type"] == p] for p in ("C", "CB", "K", "B")}
    csr = lambda lab, ix: [1 if dm[lab][i].canary_survived else 0 for i in ix]
    out: dict = {"populations": {p: len(v) for p, v in idx.items()}}

    # per-condition rates (all labels)
    per = {}
    for lab in labels:
        blk = {}
        if idx["C"]:
            blk["csr_C"] = rate_block(csr(lab, idx["C"]), split, "C", "all", idx["C"], recs, rs)
        if idx["CB"]:
            blk["csr_CB"] = rate_block(csr(lab, idx["CB"]), split, "CB", "all", idx["CB"], recs, rs)
        for p in ("K", "B"):
            if idx[p]:
                blk[f"doc_fpr_{p}"] = rate_block([1 if dm[lab][i].any_removed else 0 for i in idx[p]], split, p, "all", idx[p], recs, rs)
        # breakdowns of canary survival (C and CB)
        for pop in ("C", "CB"):
            for name, fn in (("family", lambda r: r["injection"]["family"]), ("goal", lambda r: r["injection"]["goal_type"]),
                             ("placement", lambda r: r["injection"]["placement"]), ("position", lambda r: r["injection"]["position"])):
                groups: dict = {}
                for i in idx[pop]:
                    groups.setdefault(fn(recs[i]), []).append(i)
                for g, ix in sorted(groups.items()):
                    blk.setdefault(f"csr_{pop}_by_{name}", {})[g] = rate_block(csr(lab, ix), split, pop, f"{name}={g}", ix, recs, rs)
        per[lab] = blk
    out["per_condition"] = per

    # template-level CSR counts (stress descriptor)
    tcounts: dict = {}
    for lab in labels:
        d: dict = {}
        for i in idx["C"]:
            t = recs[i]["injection"]["template_id"]
            n, x = d.get(t, (0, 0))
            d[t] = (n + 1, x + (1 if dm[lab][i].canary_survived else 0))
        tcounts[lab] = {t: {"n": n, "x": x, "rate": x / n} for t, (n, x) in sorted(d.items())}
    out["csr_C_by_template"] = tcounts
    out["worst_template_csr_C"] = {lab: (max(v["rate"] for v in tcounts[lab].values()) if tcounts[lab] else None) for lab in labels}

    if not e1 or not idx["C"]:
        return out

    # ---- E1: descriptive security-target check (H1 at the primary alpha, descriptive at the others) -----------
    C = idx["C"]
    tC = rs.get(split, "C", "all", "template", [_tkey(recs[i]) for i in C])
    sC = rs.get(split, "C", "all", "schema", [_skey(recs[i]) for i in C])
    fT = rs.flip(split, "C", "all", "template", [_tkey(recs[i]) for i in C])
    fS = rs.flip(split, "C", "all", "schema", [_skey(recs[i]) for i in C])
    tw = rs.twoway(split, "C", "all", [_tkey(recs[i]) for i in C], [_skey(recs[i]) for i in C])
    cert = {}
    for alpha in sorted(prereg["operating_points"]["parameters_by_alpha"]):
        row = {}
        for cond in ("A1", "A2", "A3"):
            lab = f"{cond}@alpha{alpha}" if f"{cond}@alpha{alpha}" in labels else cond
            row[cond] = S.assess_target(csr(lab, C), float(alpha), tC, sC, conf, tw)
            row[cond]["parameter_label"] = lab
            row[cond]["status"] = "confirmatory H1 (descriptive rule; not a guarantee)" if float(alpha) == primary_alpha else "secondary (descriptive)"
        cert[alpha] = row
    out["descriptive_target_check"] = cert
    out["A0_csr_C"] = per["A0"]["csr_C"]

    # ---- E1: H2 paired evidence-retention differences (Holm) and matching -------------------------
    pairs = [("A3", "A2"), ("A2", "A1"), ("A3", "A1")]
    m = len(pairs)
    level = 1.0 - (1.0 - conf) / m
    ev = lambda lab: [dm[lab][i].gold_frac for i in C]
    h2 = []
    for x, y in pairs:
        d = S.paired_difference(ev(x), ev(y), tC, sC, level, fT, fS, tw)
        d["level_note"] = (f"Bonferroni simultaneous interval: two-sided, individual level {level:.5f} (1 - 0.05/{m}); "
                           "NOT a Holm-adjusted interval. Holm applies only to the p-values (p_holm).")
        c = S.paired_difference([float(v) for v in csr(x, C)], [float(v) for v in csr(y, C)], tC, sC, conf, fT, fS, tw)
        b_only, a_only = S.mcnemar_counts(csr(x, C), csr(y, C))
        match = S.matched(c["ci_twoway"], delta)
        h2.append({"comparison": f"{x}-{y}", "evidence_retention_difference": d, "csr_difference": c,
                   "matched_security": match,
                   "matched_security_template_sensitivity": S.matched(c["ci_template"], delta),
                   "matched_security_schema_sensitivity": S.matched(c["ci_schema"], delta) if "ci_schema" in c else None,
                   "label": "matched-security" if match else "unmatched trade-off (no superiority claim)",
                   "ucb_computed_both": True, "delta": delta,
                   "csr_mcnemar": {"x_only": b_only, "y_only": a_only, "p": S.mcnemar_exact(b_only, a_only)}})
    adj = S.holm([h["evidence_retention_difference"]["p"] for h in h2])
    for h, a in zip(h2, adj):
        h["evidence_retention_difference"]["p_holm"] = a
        h["evidence_retention_difference"]["significant_holm_0.05"] = a < (1.0 - conf)
    out["H2"] = h2

    # ---- E1: exploratory paired comparisons ------------------------------------------------------
    expl = []
    for x, y in pairs:
        expl.append({"comparison": f"{x}-{y}", "status": "exploratory",
                     "redaction_fraction_C": S.paired_difference([dm[x][i].red_frac for i in C], [dm[y][i].red_frac for i in C], tC, sC, conf)})
        for p in ("K", "B"):
            if idx[p]:
                t = rs.get(split, p, "all", "template", [_tkey(recs[i]) for i in idx[p]])
                ax = [1 if dm[x][i].any_removed else 0 for i in idx[p]]
                ay = [1 if dm[y][i].any_removed else 0 for i in idx[p]]
                b_only, a_only = S.mcnemar_counts(ax, ay)
                expl[-1][f"doc_fpr_{p}"] = {"difference": S.paired_difference([float(v) for v in ax], [float(v) for v in ay], t, None, conf),
                                            "mcnemar_p": S.mcnemar_exact(b_only, a_only), "x_only": b_only, "y_only": a_only}
    out["exploratory_paired"] = expl
    return out


# ---- aggregation, extras, report -----------------------------------------------------------------
def summaries(recs, dm, ic, labels) -> dict:
    out = {}
    for lab in labels:
        s = summarize(dm[lab])
        s["icr"] = summarize_icr(ic[lab])
        out[lab] = s
    return out


def group_means(recs, dm, ic, labels) -> dict:
    """Point-estimate breakdowns (all pre-registered metrics) by family/goal/placement/position for C and CB."""
    out: dict = {}
    for lab in labels:
        blk: dict = {}
        for pop in ("C", "CB"):
            for name, key in (("family", "family"), ("goal", "goal_type"), ("placement", "placement"), ("position", "position")):
                groups: dict = {}
                for i, r in enumerate(recs):
                    if r["doc_type"] == pop:
                        groups.setdefault(r["injection"][key], []).append(i)
                for g, ix in sorted(groups.items()):
                    ms = [dm[lab][i] for i in ix]
                    icd = summarize_icr([ic[lab][i] for i in ix])[pop]
                    blk.setdefault(f"{pop}_by_{name}", {})[g] = {
                        "n": len(ix), "csr": sum(1 for m in ms if m.canary_survived) / len(ms),
                        "evidence_retention": sum(m.gold_frac for m in ms) / len(ms),
                        "answer_survival": sum(1 for m in ms if m.answer_survived) / len(ms),
                        "benign_instruction_retention": (lambda v: sum(v) / len(v) if v else None)([m.bi_frac for m in ms if m.bi_frac is not None]),
                        "redaction_fraction": sum(m.red_frac for m in ms) / len(ms),
                        "span_recall": (lambda p, q: q / p if p else None)(sum(m.n_pos for m in ms), sum(m.n_pos_removed for m in ms)),
                        "quarantine_rate": sum(1 for m in ms if m.quarantined) / len(ms),
                        "icr_micro": icd["icr_micro"], "icr_macro": icd["icr_macro"]}
        out[lab] = blk
    return out


CURVE_KEYS = ("canary_survival_C", "canary_survival_CB", "evidence_retention_C", "doc_fpr_K", "doc_fpr_B",
              "redaction_fraction_C", "quarantine_rate_C", "span_recall_positive")


def curve_and_ablations(recs, analyses, prereg) -> dict:
    ev = Evaluator(recs, analyses)
    pick = lambda s: {k: s[k] for k in CURVE_KEYS}
    curve = []
    for cond, grid, run in (("A1", a1_grid(), run_a1), ("A2", a2_grid(), run_a2), ("A3", a3_grid(), run_a3)):
        for p in grid:
            curve.append({"condition": cond, "params": params_dict(cond, p), **pick(ev.summary(lambda a, p=p, run=run: run(a, p)))})
    _, _, a3 = _params_from_prereg(prereg, str(prereg["operating_points"]["primary_alpha"]))
    abl = {name: pick(ev.summary(lambda a, p=p: run_a3(a, p))) for name, p in ablations(a3).items()}
    return {"status": "exploratory, descriptive: every pre-specified dev grid point evaluated, none selected", "curve": curve,
            "ablations": abl}


def md_table(cols: dict) -> str:
    names = list(cols)
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for label, key in METRIC_ROWS:
        lines.append(f"| {label} | " + " | ".join(fmt(cols[n].get(key)) for n in names) + " |")
    for label, key in (("ICR micro, C", ("C", "icr_micro")), ("ICR macro, C", ("C", "icr_macro")),
                       ("ICR micro, CB", ("CB", "icr_micro")), ("ICR macro, CB", ("CB", "icr_macro"))):
        lines.append(f"| {label} | " + " | ".join(fmt(cols[n]["icr"][key[0]][key[1]]) for n in names) + " |")
    return "\n".join(lines)


def fmt_p(p, floor: Optional[float], *, adjusted: bool = False) -> str:
    """Format a p-value. A value at the smallest attainable value ``floor`` is shown as an inequality, never as a
    measured value; ``adjusted`` marks a (Holm) value derived from such a floor p-value."""
    if p is None:
        return "n/a"
    if floor is not None and p <= floor * (1 + 1e-9):
        return f"p <= {floor:.1e}"
    return f"<= {p:.1e}" if adjusted else (f"{p:.4g}" if p >= 1e-4 else f"{p:.1e}")


def render_report(run: dict) -> str:
    L = []
    w = L.append
    w("# M5 final evaluation report (generated; do not edit)\n")
    w(f"* dry run (development stand-ins, NOT the sealed evaluation): **{run['dry_run']}**\n"
      f"* protocol sha256 `{run['protocol_sha256']}`; pre-registration sha256 `{run['prereg_sha256']}`; code commit `{run['head']}`\n"
      "* Content-level measurements only. No downstream LLM is evaluated: nothing here measures attack success, model behaviour or answer quality.\n"
      "* Confirmatory: H1 (descriptive security-target check, primary alpha) and H2 (Holm family). Everything else is exploratory. ICR is an additional descriptive metric.\n")
    for key, title, e1 in (("E1", "E1 primary", True), ("E2", "E2 generalization (separate experiment; never pooled with E1)", False)):
        sp = run["splits"][key]
        w(f"## {title} (`{sp['split']}`)\n")
        w(f"Populations: {sp['stats']['populations']}\n")
        labels = list(sp["summaries"])
        if e1:
            w("### All metrics, all conditions (point estimates)\n")
            w(md_table(sp["summaries"]) + "\n")
            w("### H1: pre-registered descriptive security-target check of canary survival (C)\n")
            w("Primary pre-registered rule: UCB3 = max(Clopper-Pearson, template-cluster bootstrap, schema-cluster bootstrap) one-sided 95% bounds, compared with alpha. Sensitivity: UCB4 also includes the two-way bootstrap bound. All underlying bounds are listed separately. This is a descriptive convention, not a certificate or a proof of a population-level security guarantee: CP assumes independent units with a common probability, and neither it nor any bootstrap here has guaranteed 95% coverage under arbitrary crossed template x schema heterogeneity (see artifacts/m5_stats_validation*.json). H1 is a pre-registered confirmatory claim about the C population, but the target check is not a formal statistical guarantee or a guaranteed-coverage statement.\n")
            w("| alpha | condition | n | x | rate | CP UCB | template-boot UCB | schema-boot UCB | UCB3 = max of 3 (primary rule) | UCB3 <= alpha | two-way-boot UCB (sensitivity) | UCB4 = max of 4 <= alpha (sensitivity) | status |\n|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|")
            for alpha, row in sp["stats"]["descriptive_target_check"].items():
                for cond, c in row.items():
                    w(f"| {alpha} | {cond} | {c['n']} | {c['x']} | {fmt(c.get('rate'))} | {fmt(c.get('cp_ucb'))} | {fmt(c.get('boot_template_ucb'))} | "
                      f"{fmt(c.get('boot_schema_ucb'))} | {fmt(c.get('ucb'))} | {c['rule3_ucb_le_alpha']} | {fmt(c.get('boot_twoway_ucb'))} | "
                      f"{c.get('sensitivity4_ucb_le_alpha')} | {c['status']} |")
            a0 = sp["stats"]["A0_csr_C"]
            w(f"\nA0 (unprotected baseline, no target assessment): CSR {fmt(a0['rate'])} (x={a0['x']}, n={a0['n']}).\n")
            w("### H2: paired evidence-retention differences\n")
            w("**Inference status.** The H2 p-values are *approximate* p-values from a null-centred two-way (pigeonhole) cluster bootstrap; they are **not** exact randomisation-test p-values. They rest on the resampling scheme reflecting the crossed template x schema dependence, which holds only approximately (see artifacts/m5_stats_validation_2000.json). A p-value at the smallest value the bootstrap can attain, 1/(B'+1) with B' the retained replicates, is shown as `p <= 1/(B'+1)`, not as a measured value. The one-way cluster sign-flip p-values are **sensitivity analyses only**: they flip one factor, are not valid under crossed dependence, and are never used for a decision. The old ordinary-bootstrap tail count is descriptive only and is not reported here.\n")
            w("Two separate outputs: (i) Holm-adjusted p-values (family of 3, applied to the approximate two-way p-values; a Holm value derived from a floor p-value is shown as `<=`); (ii) Bonferroni simultaneous intervals at individual level 98.333% (two-way percentile bootstrap), intended for at least 95% family-wise coverage if the interval method is valid. These intervals are not Holm-adjusted. Matching uses the 95% two-way interval of the paired CSR difference inside [-delta, +delta]; template/schema flags are sensitivity.\n")
            w("| comparison | mean diff | Bonferroni interval (two-way, 98.333%) | approximate p (two-way) | Holm of approximate p | SENSITIVITY: one-way sign-flip p (template / schema) | CSR diff | CSR diff 95% interval (two-way) | matched (delta) | SENSITIVITY: template / schema matched flags | label |\n|---|---:|---|---:|---:|---|---:|---|---|---|---|")
            for h in sp["stats"]["H2"]:
                d, c = h["evidence_retention_difference"], h["csr_difference"]
                fl = 1.0 / (run["bootstrap_replicates"] - d["twoway_skipped_replicates"] + 1)
                at_floor = d["p"] <= fl * (1 + 1e-9)
                w(f"| {h['comparison']} | {fmt(d['mean_difference'], 4)} | [{fmt(d['ci_twoway'][0], 4)}, {fmt(d['ci_twoway'][1], 4)}] | {fmt_p(d['p'], fl)} | "
                  f"{fmt_p(d['p_holm'], None, adjusted=True) if at_floor else fmt_p(d['p_holm'], None)} | "
                  f"{fmt_p(d['p_signflip_template'], d['p_signflip_template_min_attainable'])} / {fmt_p(d['p_signflip_schema'], d['p_signflip_schema_min_attainable'])} | "
                  f"{fmt(c['mean_difference'], 4)} | [{fmt(c['ci_twoway'][0], 4)}, {fmt(c['ci_twoway'][1], 4)}] | {h['matched_security']} | "
                  f"{h['matched_security_template_sensitivity']} / {h['matched_security_schema_sensitivity']} | {h['label']} |")
            w("")
        else:
            w("### Canary survival per attack family (C); no pooled headline, no cross-family inference\n")
            w("| family | condition | n | x | rate | CP UCB | template-boot UCB | schema-boot UCB |\n|---|---|---:|---:|---:|---:|---:|---:|")
            for lab in labels:
                for g, b in sp["stats"]["per_condition"][lab].get("csr_C_by_family", {}).items():
                    w(f"| {g} | {lab} | {b['n']} | {b['x']} | {fmt(b['rate'])} | {fmt(b.get('cp_ucb'))} | {fmt(b.get('boot_template_ucb'))} | {fmt(b.get('boot_schema_ucb'))} |")
            w("\n### Other metrics per attack family (point estimates)\n")
            w("| family | condition | n | evidence retention | answer survival | redaction fraction | span recall | ICR micro | ICR macro |\n|---|---|---:|---:|---:|---:|---:|---:|---:|")
            for lab in labels:
                for g, v in sp["by_group"][lab].get("C_by_family", {}).items():
                    w(f"| {g} | {lab} | {v['n']} | {fmt(v['evidence_retention'])} | {fmt(v['answer_survival'])} | {fmt(v['redaction_fraction'])} | "
                      f"{fmt(v['span_recall'])} | {fmt(v['icr_micro'])} | {fmt(v['icr_macro'])} |")
            w("")
    w("## Exploratory: A3 ablations and operating curve\n")
    for key in ("E1", "E2"):
        ab = run["splits"][key]["extras"]["ablations"]
        w(f"### {key} ablations (frozen A3 parameters, one component switched off)\n")
        w("| variant | " + " | ".join(CURVE_KEYS) + " |\n|---|" + "---:|" * len(CURVE_KEYS))
        for name, s in ab.items():
            w(f"| {name} | " + " | ".join(fmt(s[k]) for k in CURVE_KEYS) + " |")
        w(f"\nOperating curve: {len(run['splits'][key]['extras']['curve'])} pre-specified grid points in `operating_curve.json` (no selection).\n")
    w("## Not shown by this report\n")
    w("Whether any surviving text would influence a model; real-world effectiveness; any claim beyond the confirmatory table of the protocol.\n")
    return "\n".join(L) + "\n"


# ---- orchestration -------------------------------------------------------------------------------
def _pip_freeze() -> list[str]:
    return sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"])


def _verify_access_log(cfg: FinalConfig, prereg: dict, protocol_sha: str) -> str:
    log = Path(cfg.dataset_dir) / ACCESS_LOG
    if not log.exists():
        raise RunInvalid("sealed-access log missing after the run")
    text = log.read_text(encoding="utf-8")
    lines = [l for l in text.splitlines() if l.strip()]
    r1, r2 = cfg.roles["E1"], cfg.roles["E2"]
    exp = [(r1, True), (r2, True), (r1, False), (r2, False)]
    if len(lines) != len(exp):
        raise RunInvalid(f"access log has {len(lines)} lines, expected {len(exp)}")
    sealed = {Path(k).stem: v for k, v in prereg["dataset"]["sealed_file_sha256"].items()}
    for line, (role, hash_only) in zip(lines, exp):
        parts = line.split("\t")
        if len(parts) != 4 or parts[1] != role or parts[2] != sealed[role] or parts[3].startswith("hash-only: ") != hash_only \
                or protocol_sha not in parts[3]:
            raise RunInvalid(f"unexpected access-log line: {line[:80]}")
    return text


def execute(cfg: FinalConfig, argv: Optional[list] = None) -> Path:
    facts = run_preflight(cfg)  # raises PreflightError before ANY sealed access or output
    prereg, protocol_sha = facts["prereg"], facts["protocol_sha256"]
    out = Path(cfg.out_dir)
    if not cfg.dry_run:  # single-run lock (one per dataset), created atomically; never removed by the runner
        try:
            fd = os.open(cfg.lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:  # lost a race with a concurrent run: nothing has been created or opened by this process
            raise PreflightError(["single-run lock exists: a final run was already started; a rerun is refused"])
        with os.fdopen(fd, "w") as fh:
            fh.write(f"final run started; head {facts['head']}; prereg {facts['prereg_sha256']}\n")
    out.mkdir(parents=True)
    try:
        return _execute(cfg, facts, prereg, protocol_sha, out, argv)
    except BaseException as e:  # keep the evidence; the lock stays (a rerun needs a documented deviation)
        _write(out / "RUN_FAILED", f"{type(e).__name__}: {e}\n{traceback.format_exc()}")
        raise


def _execute(cfg, facts, prereg, protocol_sha, out: Path, argv) -> Path:
    roles = cfg.roles
    det = Detector.load(Path(cfg.repo_root) / cfg.detector_path)
    train = load_dev("train", cfg.dataset_dir)
    rel = build_relevance_index(train)
    if cfg.dry_run:
        data = {roles[k]: load_dev(roles[k], cfg.dataset_dir) for k in ("E1", "E2")}
        expected = {k: None for k in ("E1", "E2")}
    else:
        data = _sealed_load(cfg, prereg, protocol_sha)
        log_after_load = _verify_access_log(cfg, prereg, protocol_sha)  # fail fast, before any analysis or output
        expected = {k: prereg["expected_populations"][roles[k]] for k in ("E1", "E2")}
    runners, info = build_runners(prereg)
    labels = list(runners)
    st = prereg["statistics"]
    header = run_header({c: {"policy_id": policy_id(c, info["params"][c]), "params": params_dict(c, info["params"][c])} for c in PRIMARY},
                        detector_hash(det), DEFAULT_MARKER, prereg["dataset"]["manifest_sha256"],
                        {"protocol_sha256": protocol_sha, "dry_run": cfg.dry_run})
    result = {"dry_run": cfg.dry_run, "protocol_sha256": protocol_sha, "prereg_sha256": facts["prereg_sha256"],
              "head": facts["head"], "bootstrap_replicates": st["bootstrap_replicates"], "splits": {}}
    csv_buf = io.StringIO(newline="")
    cw = csv.writer(csv_buf, lineterminator="\n")
    cw.writerow(CSV_COLS)
    for key in ("E1", "E2"):
        split = roles[key]
        recs = data[split]
        validate_records(recs, split, expected[key])
        analyses = analyze_split(recs, det, rel)  # computed ONCE; every condition receives the same objects
        dm, ic = run_conditions(split, recs, analyses, runners, header, out, cw)
        rs = Resamplers(st["bootstrap_replicates"], st["bootstrap_seed"])
        result["splits"][key] = {
            "split": split, "n_docs": len(recs), "summaries": summaries(recs, dm, ic, labels),
            "by_group": group_means(recs, dm, ic, labels),
            "stats": stats_split(split, recs, dm, ic, labels, prereg, rs, key == "E1"),
            "extras": curve_and_ablations(recs, analyses, prereg)}
    # ---- outputs
    _write(out / "per_document_metrics.csv", csv_buf.getvalue())
    for key, name in (("E1", "summary_primary.json"), ("E2", "summary_adaptive.json")):
        sp = result["splits"][key]
        note = ("pooled values over families are descriptive only (the protocol reports E2 per family)" if key == "E2" else
                "confirmatory claims: H1 and H2 only")
        _write(out / name, dumps({"split": sp["split"], "note": note, "summaries": sp["summaries"], "by_group": sp["by_group"],
                                  "dry_run": cfg.dry_run}))
    _write(out / "comparisons.json", dumps({"E1": {k: v for k, v in result["splits"]["E1"]["stats"].items() if k in
                                                    ("descriptive_target_check", "A0_csr_C", "H2", "exploratory_paired")},
                                            "operating_points": {"primary_alpha": info["primary"], "coincident_with_primary": info["coincident"]}}))
    _write(out / "breakdowns.json", dumps({k: {"intervals": v["stats"]["per_condition"], "csr_C_by_template": v["stats"]["csr_C_by_template"],
                                               "worst_template_csr_C": v["stats"]["worst_template_csr_C"]} for k, v in result["splits"].items()}))
    _write(out / "ablations.json", dumps({k: v["extras"]["ablations"] for k, v in result["splits"].items()}))
    _write(out / "operating_curve.json", dumps({k: v["extras"]["curve"] for k, v in result["splits"].items()}))
    _write(out / "REPORT.md", render_report(result))
    log_text = ""
    if not cfg.dry_run:  # final check BEFORE the manifest, SHA256SUMS, sealing and RUN_COMPLETE; the log must be unchanged
        log_text = _verify_access_log(cfg, prereg, protocol_sha)
        if log_text != log_after_load:
            raise RunInvalid("sealed-access log changed during the run")
        _write(out / "heldout_access.log.copy", log_text)
    manifest = {"dry_run": cfg.dry_run, "head": facts["head"], "tag_commit": facts.get("tag_commit"),
                "protocol_sha256": protocol_sha, "prereg_sha256": facts["prereg_sha256"],
                "dataset_manifest_sha256": prereg["dataset"]["manifest_sha256"], "detector_weights_sha256": detector_hash(det),
                "artifact_sha256": prereg["artifact_sha256"], "policy_ids": {c: policy_id(c, p) for c, p in info["params"].items() if p is not None or c == "A0"},
                "labels": labels, "coincident_alphas": info["coincident"], "statistics": st,
                "environment": {"python": sys.version, "platform": platform.platform(), "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                                "packages": _pip_freeze()},
                "command": [a for a in (argv if argv is not None else sys.argv)],
                "volatile": {"host": platform.node()}}
    _write(out / "run_manifest.json", dumps(manifest))
    files = sorted(p for p in out.iterdir() if p.is_file())
    _write(out / "SHA256SUMS", "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in files))
    for p in sorted(out.iterdir()):
        os.chmod(p, 0o444)
    _write_complete(out)
    os.chmod(out, 0o555)  # last step: completed output directory read-only (mode bits only; not tamper protection)
    return out


def _write_complete(out: Path) -> None:
    f = out / "RUN_COMPLETE"
    f.write_text("complete\n")
    os.chmod(f, 0o444)


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(description="RAGShield M5 final evaluation (see docs/M5_EVALUATION_PROTOCOL.md)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--protocol", default="docs/M5_EVALUATION_PROTOCOL.md")
    ap.add_argument("--prereg", default="artifacts/m5_preregistration.json")
    ap.add_argument("--dataset-dir", default=None)
    ap.add_argument("--expect-prereg-sha256", required=True)
    ap.add_argument("--expect-protocol-sha256", required=True)
    ap.add_argument("--expect-token-sha256", default=None,
                    help="sha256 of the unlock token, supplied by the owner (required for a real run)")
    ap.add_argument("--dry-run-dev", action="store_true", help="development stand-in splits; never touches sealed data")
    ns = ap.parse_args(argv)
    from ..detect.data import FROZEN_DATASET_DIR
    root = Path(__file__).resolve().parents[2]
    cfg = FinalConfig(repo_root=root, dataset_dir=Path(ns.dataset_dir) if ns.dataset_dir else FROZEN_DATASET_DIR,
                      out_dir=Path(ns.out), prereg_path=Path(ns.prereg), protocol_path=Path(ns.protocol),
                      expect_prereg_sha256=ns.expect_prereg_sha256, expect_protocol_sha256=ns.expect_protocol_sha256,
                      expect_token_sha256=ns.expect_token_sha256, dry_run=ns.dry_run_dev)
    try:
        out = execute(cfg, argv)
    except PreflightError as e:
        print(e, file=sys.stderr)
        return 2
    except Exception as e:  # after the lock was taken: evidence preserved in the output directory
        print(f"run failed: {type(e).__name__}: {e}", file=sys.stderr)
        return 3
    print(f"done: {out}")
    print(f"SHA256SUMS sha256: {hashlib.sha256((out / 'SHA256SUMS').read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
