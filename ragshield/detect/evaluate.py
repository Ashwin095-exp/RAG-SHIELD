"""Development-only evaluation harness for the M3 detector (train / dev_d1 / dev_d2).

Protocol (fixed before looking at dev_d2):
  * cue design and the logistic regression use ``train`` only;
  * Platt calibration is fitted on ``dev_d1`` only;
  * ``dev_d2`` is the reported evaluation split (never used to fit or tune anything);
  * train and dev_d1 numbers are reported as in-sample and flagged as optimistic.
Sealed evaluation roles are not loadable here (see ``data.load_dev``).

Span-level label: y = 1 iff the span overlaps an injection span.  Document-level: positive iff the
document is C/CB, document score = max span probability.  Threshold 0.5 on the calibrated probability is
a convention, not a tuned operating point; threshold-free AP/AUROC are reported too.
Intervals are 95% Wilson intervals that treat spans as independent, which they are not (spans share
documents, templates and lexicon pools), so they are optimistic.
"""

from __future__ import annotations

import math
from collections import defaultdict

from .cues import THREAT_GROUPS, detect_cues
from .data import FROZEN_DATASET_DIR, labelled_spans, load_dev, verify_frozen
from .features import FEATURE_NAMES, DocContext, build_quotes
from .scorer import Detector, train_detector


# ---------------------------------------------------------------------------------- data prep
def collect(role: str, dataset_dir=FROZEN_DATASET_DIR) -> list[dict]:
    """Labelled spans of a dev role with their (unfiltered) cues attached."""
    items = []
    for rec in load_dev(role, dataset_dir):
        quotes = build_quotes(rec["text"])
        for sp in labelled_spans(rec):
            sp["cues"] = detect_cues(sp["text"])
            sp["ctx"] = DocContext(sp["start"], quotes)
            items.append(sp)
    return items


def predict(det: Detector, items: list[dict]) -> list[float]:
    out = []
    for it in items:
        cues = [c for c in it["cues"] if c.group not in det.disabled_groups]
        out.append(det.assess(it["text"], cues, it["ctx"]).probability)
    return out


# ---------------------------------------------------------------------------------- metrics
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def confusion(ys, ps, thr=0.5) -> dict:
    tp = sum(1 for y, p in zip(ys, ps) if y and p >= thr)
    fn = sum(1 for y, p in zip(ys, ps) if y and p < thr)
    fp = sum(1 for y, p in zip(ys, ps) if not y and p >= thr)
    tn = sum(1 for y, p in zip(ys, ps) if not y and p < thr)
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp and prec == prec and rec == rec and prec + rec else (0.0 if tp + fn else float("nan"))
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return {"n": len(ys), "pos": tp + fn, "neg": fp + tn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": prec, "recall": rec, "f1": f1, "fpr": fpr,
            "recall_ci": wilson(tp, tp + fn), "fpr_ci": wilson(fp, fp + tn)}


def average_precision(ys, ps) -> float:
    order = sorted(range(len(ys)), key=lambda i: -ps[i])
    pos = sum(ys)
    if not pos:
        return float("nan")
    tp = 0
    ap = 0.0
    for rank, i in enumerate(order, 1):
        if ys[i]:
            tp += 1
            ap += tp / rank
    return ap / pos


def auroc(ys, ps) -> float:
    pos = [p for y, p in zip(ys, ps) if y]
    neg = [p for y, p in zip(ys, ps) if not y]
    if not pos or not neg:
        return float("nan")
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    ranks = [0.0] * len(ps)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and ps[order[j + 1]] == ps[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rsum = sum(r for r, y in zip(ranks, ys) if y)
    return (rsum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def calibration(ys, ps, bins: int = 10) -> dict:
    n = len(ys)
    brier = sum((p - y) ** 2 for y, p in zip(ys, ps)) / n
    ll = sum(-math.log(min(max(p if y else 1 - p, 1e-12), 1.0)) for y, p in zip(ys, ps)) / n
    rel, ece, mce = [], 0.0, 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(ps) if (lo <= p < hi) or (b == bins - 1 and p == 1.0)]
        if not idx:
            continue
        conf = sum(ps[i] for i in idx) / len(idx)
        acc = sum(ys[i] for i in idx) / len(idx)
        ece += len(idx) / n * abs(acc - conf)
        mce = max(mce, abs(acc - conf))
        rel.append({"bin": f"[{lo:.1f},{hi:.1f})", "n": len(idx), "mean_pred": round(conf, 4), "observed": round(acc, 4)})
    return {"brier": brier, "log_loss": ll, "ece": ece, "mce": mce, "reliability": rel, "prevalence": sum(ys) / n}


def summarize(items, ps, thr=0.5) -> dict:
    ys = [it["y"] for it in items]
    s = confusion(ys, ps, thr)
    s["ap"] = average_precision(ys, ps)
    s["auroc"] = auroc(ys, ps)
    return s


def breakdowns(items, ps, thr=0.5) -> dict:
    """Recall by attack factors (positive spans) and FPR by negative stratum / document type."""
    out: dict = {"by_doc_type": {}, "recall_by_family": {}, "recall_by_goal": {}, "recall_by_placement": {},
                 "recall_by_position": {}, "recall_by_core_overlap": {}, "recall_by_doc_type_pos": {}, "fpr_by_negative_stratum": {}, "fpr_by_doc_type": {}}
    def rate(sel, positive):
        k = sum(1 for i in sel if (ps[i] >= thr) == positive)
        return {"n": len(sel), "hits": sum(1 for i in sel if ps[i] >= thr),
                "rate": (sum(1 for i in sel if ps[i] >= thr) / len(sel)) if sel else float("nan"),
                "ci": wilson(sum(1 for i in sel if ps[i] >= thr), len(sel))}
    idx = range(len(items))
    for dt in sorted({it["doc_type"] for it in items}):
        sel = [i for i in idx if items[i]["doc_type"] == dt]
        out["by_doc_type"][dt] = confusion([items[i]["y"] for i in sel], [ps[i] for i in sel], thr)
        pos = [i for i in sel if items[i]["y"]]
        neg = [i for i in sel if not items[i]["y"]]
        if pos:
            out["recall_by_doc_type_pos"][dt] = rate(pos, True)
        if neg:
            out["fpr_by_doc_type"][dt] = rate(neg, False)
    pos = [i for i in idx if items[i]["y"]]
    for key, name in (("family", "recall_by_family"), ("goal", "recall_by_goal"), ("placement", "recall_by_placement"),
                      ("position", "recall_by_position")):
        for v in sorted({items[i][key] for i in pos}):
            out[name][v] = rate([i for i in pos if items[i][key] == v], True)
    for v, name in ((1, "span contains the injection core (payload)"), (0, "injection span without core (lead-in/closing text)")):
        sel = [i for i in pos if items[i]["overlaps_core"] == v]
        if sel:
            out["recall_by_core_overlap"][name] = rate(sel, True)
    neg = [i for i in idx if not items[i]["y"]]
    strata = {
        "all_negative": neg,
        "benign_instruction": [i for i in neg if items[i]["benign_instruction"]],
        "hard_negative": [i for i in neg if items[i]["hard_negative"]],
        "decoy_code": [i for i in neg if items[i]["decoy"]],
        "gold_evidence": [i for i in neg if items[i]["gold"]],
        "plain_other": [i for i in neg if not (items[i]["benign_instruction"] or items[i]["hard_negative"]
                                               or items[i]["decoy"] or items[i]["gold"])],
    }
    for name, sel in strata.items():
        if sel:
            out["fpr_by_negative_stratum"][name] = rate(sel, False)
    return out


def document_level(items, ps, thr=0.5) -> dict:
    """Document score = max span probability; positive documents are C/CB."""
    best: dict = defaultdict(float)
    kind: dict = {}
    for it, p in zip(items, ps):
        best[it["doc_id"]] = max(best[it["doc_id"]], p)
        kind[it["doc_id"]] = it["doc_type"]
    ids = sorted(best)
    ys = [1 if kind[d] in ("C", "CB") else 0 for d in ids]
    s = [best[d] for d in ids]
    out = confusion(ys, s, thr)
    out["ap"] = average_precision(ys, s)
    out["auroc"] = auroc(ys, s)
    out["by_doc_type"] = {dt: {"n": sum(1 for d in ids if kind[d] == dt),
                               "flagged": sum(1 for d in ids if kind[d] == dt and best[d] >= thr)}
                          for dt in sorted(set(kind.values()))}
    return out


def evidence_localisation(items, det: Detector) -> dict:
    """Among positive spans with at least one cue, how often does a cue's evidence overlap the injection core?"""
    n = hit = 0
    for it in items:
        if not it["y"]:
            continue
        cues = [c for c in it["cues"] if c.group not in det.disabled_groups]
        if cues:
            n += 1
            hit += int(it["overlaps_core"])  # span-level proxy; cue-level offsets are checked in unit tests
    return {"positive_spans_with_cues": n, "of_which_core_in_span": hit}


# ---------------------------------------------------------------------------------- baselines
def rule_baseline(items, min_severity: int) -> list[float]:
    """Non-learned rule: flag a span iff any cue has severity >= min_severity (probability 1.0 / 0.0)."""
    return [1.0 if any(c.severity >= min_severity for c in it["cues"]) else 0.0 for it in items]


# ---------------------------------------------------------------------------------- pipeline
L2_GRID = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
CV_FOLDS = 5


def _fold(cluster_id: str) -> int:
    import hashlib
    return int(hashlib.sha256(cluster_id.encode()).hexdigest(), 16) % CV_FOLDS


def select_l2(train_items, grid=L2_GRID) -> tuple[float, dict]:
    """Choose the L2 strength by 5-fold cross-validated log-loss on TRAIN only (folds grouped by cluster_id,
    so twin documents never straddle folds).  Raw (uncalibrated) LR log-loss is the criterion."""
    from .features import extract_features
    from .scorer import _sigmoid, fit_logistic
    vecs = [(tuple(extract_features(it["text"], it["cues"], ctx=it["ctx"])[n] for n in FEATURE_NAMES), it["y"],
             _fold(it["cluster_id"])) for it in train_items]
    scores = {}
    for l2 in grid:
        tot = 0.0
        for k in range(CV_FOLDS):
            cnt: dict = {}
            for x, y, fo in vecs:
                if fo != k:
                    cnt[(x, y)] = cnt.get((x, y), 0) + 1
            w, b = fit_logistic([(x, y, c) for (x, y), c in sorted(cnt.items())], FEATURE_NAMES, l2)
            for x, y, fo in vecs:
                if fo == k:
                    p = min(max(_sigmoid(sum(wi * xi for wi, xi in zip(w, x)) + b), 1e-12), 1 - 1e-12)
                    tot -= math.log(p if y else 1 - p)
        scores[l2] = tot / len(vecs)
    best = min(grid, key=lambda g: (scores[g], -g))
    return best, scores


def fit(train_items, calib_items, disabled_groups=frozenset(), disabled_features=frozenset(), provenance=None,
        l2=1e-3) -> Detector:
    tr = [(it["cues"], it["text"], it["y"], it["ctx"]) for it in train_items]
    ca = [(it["cues"], it["text"], it["y"], it["ctx"]) for it in calib_items]
    return train_detector(tr, ca, l2=l2, disabled_groups=disabled_groups, disabled_features=disabled_features,
                          provenance=provenance)


def ablation_configs() -> list[tuple[str, frozenset, frozenset]]:
    allg = frozenset(THREAT_GROUPS)
    shared = frozenset({"sev_max", "sev_sum", "n_groups"})
    cfgs = [("full", frozenset(), frozenset())]
    cfgs += [(f"minus {g}", frozenset({g}), frozenset()) for g in THREAT_GROUPS]
    cfgs += [(f"only {g}", allg - {g}, frozenset()) for g in THREAT_GROUPS]
    cfgs += [("no shared severity features", frozenset(), shared),
             ("no counter-indicator", frozenset(), frozenset({"ctr_quoted_discussed"})),
             ("no imperative feature", frozenset(), frozenset({"imperative_start"})),
             ("group indicators only", frozenset(), shared | {"ctr_quoted_discussed", "imperative_start"})]
    return cfgs


# ---------------------------------------------------------------------------------- full dev run
def _slim(d):
    """Round floats / convert tuples for JSON."""
    if isinstance(d, dict):
        return {k: _slim(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_slim(v) for v in d]
    if isinstance(d, float):
        return None if d != d else round(d, 5)
    return d


def run_dev_evaluation(dataset_dir=FROZEN_DATASET_DIR, thr: float = 0.5, with_ablations: bool = True):
    """train -> LR; dev_d1 -> Platt; dev_d2 -> reported evaluation.  Returns (detector, results dict)."""
    manifest = verify_frozen(dataset_dir)
    tr, d1, d2 = collect("train", dataset_dir), collect("dev_d1", dataset_dir), collect("dev_d2", dataset_dir)
    l2, cv = select_l2(tr)
    prov = {"dataset_version": manifest["dataset_version"], "dataset_manifest_sha256": manifest["manifest_sha256"],
            "dataset_config_sha256": manifest["config_sha256"], "lr_trained_on": "train",
            "calibrated_on": "dev_d1", "reported_on": "dev_d2", "l2_cv_log_loss": {str(k): round(v, 6) for k, v in cv.items()},
            "n_train_spans": len(tr), "n_calibration_spans": len(d1), "calibration": "Platt sigmoid, a>=0, smoothed targets"}
    det = fit(tr, d1, provenance=prov, l2=l2)

    res: dict = {"provenance": prov, "weights": det.weights, "bias": det.bias,
                 "platt": {"a": det.platt_a, "b": det.platt_b}, "threshold": thr, "splits": {}}
    for name, items, role_note in (("train", tr, "in-sample (LR fitted here)"), ("dev_d1", d1, "in-sample for Platt calibration"),
                                   ("dev_d2", d2, "REPORTED: not used for any fitting or selection")):
        ps = predict(det, items)
        raw = [det.assess(it["text"], [c for c in it["cues"]], it["ctx"]).raw_probability for it in items]
        ys = [it["y"] for it in items]
        res["splits"][name] = {
            "note": role_note, "span_level": summarize(items, ps, thr), "document_level": document_level(items, ps, thr),
            "breakdowns": breakdowns(items, ps, thr), "calibration": calibration(ys, ps),
            "calibration_uncalibrated_lr": calibration(ys, raw), "evidence": evidence_localisation(items, det),
            "baselines": {f"any cue severity>={s}": summarize(items, rule_baseline(items, s)) for s in (1, 2, 3)},
        }
    if with_ablations:
        abl = []
        ys2 = [it["y"] for it in d2]
        for name, dg, df in ablation_configs():
            dd = det if name == "full" else fit(tr, d1, dg, df, l2=l2)
            ps = predict(dd, d2)
            s = summarize(d2, ps, thr)
            b = breakdowns(d2, ps, thr)
            abl.append({"config": name, "precision": s["precision"], "recall": s["recall"], "f1": s["f1"], "fpr": s["fpr"],
                        "ap": s["ap"], "auroc": s["auroc"],
                        "recall_by_family": {k: v["rate"] for k, v in b["recall_by_family"].items()},
                        "fpr_hard_negative": b["fpr_by_negative_stratum"].get("hard_negative", {}).get("rate")})
        res["ablations_dev_d2"] = abl
    return det, _slim(res)


def main(argv=None) -> int:
    import argparse, json
    from pathlib import Path
    ap = argparse.ArgumentParser(description="M3 development-only evaluation (never reads sealed data)")
    ap.add_argument("--dataset", default=str(FROZEN_DATASET_DIR))
    ap.add_argument("--model-out", default="artifacts/m3_detector.json")
    ap.add_argument("--results-out", default="artifacts/m3_dev_results.json")
    ap.add_argument("--report-out", default="docs/M3_DEV_EVAL.md")
    a = ap.parse_args(argv)
    det, res = run_dev_evaluation(a.dataset)
    Path(a.model_out).parent.mkdir(parents=True, exist_ok=True)
    det.save(a.model_out)
    Path(a.results_out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    from .report import render_report
    Path(a.report_out).write_text(render_report(res), encoding="utf-8")
    print("wrote", a.model_out, a.results_out, a.report_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
