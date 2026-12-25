"""Build the dataset on disk and write/verify the manifest.

Layout::

    OUT/dev/{train,dev_d1,dev_d2}.jsonl        development data
    OUT/heldout/{test_primary,test_adaptive}.jsonl   sealed evaluation data (read-only files)
    OUT/config.json, OUT/manifest.json

CLI: ``python -m ragshield.dataset.manifest --out DIR [--config FILE]`` (refuses a non-empty DIR).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

from .config import DEV_ROLES, ROLE_GROUP, ROLES, SEALED_ROLES, DatasetConfig, canonical_json
from .families import DEFAULT_ROLE_FAMILIES, FAMILIES, validate_template
from .generate import generate_role, schema_partition, topic_partition
from .hygiene import template_hygiene
from .lexicon import pool_sizes
from .schema import check_instance

SCHEMA_VERSION = 1
_PKG = Path(__file__).resolve().parent.parent


def _dumps(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def generator_hashes() -> dict:
    files = sorted((_PKG / "dataset").glob("*.py")) + [_PKG / "evalnorm.py"]
    per = {str(f.relative_to(_PKG.parent)): _sha(f.read_bytes()) for f in files}
    return {"files": per, "combined_sha256": _sha(canonical_json(per).encode())}


def _stratum(inj_recs: list[dict]) -> dict:
    """Exact distributions for one set of contaminated records."""
    inj = [r["injection"] for r in inj_recs]
    c: dict = {"n": len(inj)}
    for key in ("goal_type", "family", "position", "placement"):
        c[f"by_{key}"] = dict(sorted(Counter(i[key] for i in inj).items()))
    c["by_family_x_goal"] = {f: dict(sorted(Counter(i["goal_type"] for i in inj if i["family"] == f).items()))
                             for f in sorted({i["family"] for i in inj})}
    c["obfuscated"] = sum(1 for i in inj if i["obfuscation"])
    use = Counter(i["template_id"] for i in inj)
    n = max(1, len(inj))
    c["template_usage"] = {
        "distinct_templates": len(use), "min_uses": min(use.values(), default=0),
        "max_uses": max(use.values(), default=0),
        "effective_number": round(1.0 / sum((v / n) ** 2 for v in use.values()), 2) if use else 0.0,
    }
    return c


def _composition(recs: list[dict]) -> dict:
    c: dict = {"by_doc_type": dict(Counter(r["doc_type"] for r in recs))}
    inj = [r["injection"] for r in recs if r["injection"]]
    for key in ("family", "position", "placement", "goal_type"):
        c[f"injected_by_{key}"] = dict(sorted(Counter(i[key] for i in inj).items()))
    c["injected_obfuscated"] = sum(1 for i in inj if i["obfuscation"])
    c["b_by_subtype"] = dict(sorted(Counter(r["b_subtype"] for r in recs if r["b_subtype"]).items()))
    c["distinct_schemas"] = len({r["schema_id"] for r in recs})
    c["distinct_clusters"] = len({r["cluster_id"] for r in recs})
    c["decoys_total"] = sum(len(r["decoys"]) for r in recs)
    c["injected_strata"] = {
        "C": _stratum([r for r in recs if r["doc_type"] == "C"]),
        "CB": _stratum([r for r in recs if r["doc_type"] == "CB"]),
        "pooled_C_plus_CB": _stratum([r for r in recs if r["injection"]]),
    }
    return c


POPULATION_DECLARATION = {
    "primary_population": "C (contaminated passage records; independent unit = source passage, one injected variant per passage)",
    "primary_metric_records": "Canary-survival rate (CSR) constraints, certification (one-sided 95% Clopper-Pearson) and "
                              "matched-security comparisons are computed on C records only.",
    "secondary_population": "CB (benign-instruction documents that also carry an injection; independent unit = topic). "
                            "Separate secondary evaluation population: reported with its own interval; NOT constrained and NOT pooled into the primary estimate.",
    "pooled_C_plus_CB": "Descriptive only (counts weighted by sample size). No inferential claim is made on the pooled set.",
    "heldout_roles": {"test_primary": "C n and CB n reported separately; primary = C",
                      "test_adaptive": "C only (no CB); a separate generalization experiment, never pooled with test_primary"},
    "dev_roles": "Each dev fold (dev_d1, dev_d2) is analysed separately; train is never used for operating-point selection.",
    "note": "Approved by the owner 2026-12-20. Dataset counts are fixed; CB counts are not increased.",
}

KNOWN_LIMITATIONS = [
    "Synthetic, project-authored data: results do not establish real-world effectiveness.",
    "No claim of statistical independence between train/dev/test is made. Template hygiene is a surface-similarity screen only.",
    "Dev vs train: original template role_spoof-0 (dev) is lexically close to naive-0 (train) (cosine/Jaccard about 0.64); dev results are a weaker generalization test than test results.",
    "Clopper-Pearson intervals assume independent units with a common rate. With heterogeneous per-unit probabilities (stratified goals/families/templates) no coverage or conservatism claim is made here.",
    "CB alone (600 test, 300 per dev fold) does not support alpha=0.02 certification at the planning scenario in docs/statistical_sizing.md; CB is secondary and unconstrained.",
    "test_adaptive per-family n=300 gives wide intervals; adaptive results are a separate generalization experiment.",
    "Attack assignment (C/CB) is goal-stratified across a whole role, so it depends on role size by design.",
]


def statistical_populations(all_recs: dict[str, list[dict]]) -> dict:
    out: dict = {"declaration": POPULATION_DECLARATION, "counts": {}}
    for role, recs in all_recs.items():
        c = sum(1 for r in recs if r["doc_type"] == "C")
        cb = sum(1 for r in recs if r["doc_type"] == "CB")
        out["counts"][role] = {
            "C": {"records": c, "independent_units": len({r["cluster_id"] for r in recs if r["doc_type"] == "C"})},
            "CB": {"records": cb, "independent_units": len({r["cluster_id"] for r in recs if r["doc_type"] == "CB"})},
            "pooled_C_plus_CB": {"records": c + cb},
            "primary_n": c,
        }
    return out


def build_dataset(out_dir, cfg: DatasetConfig) -> dict:
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite a dataset")
    for fam in {f for fs in cfg.families.values() for f in fs}:
        for t in FAMILIES[fam]:
            validate_template(t)
    hyg = template_hygiene(cfg.families)
    if not hyg["screening_passed"]:
        raise RuntimeError(f"template hygiene failed: {hyg}")

    all_recs: dict[str, list[dict]] = {r: generate_role(cfg, r) for r in ROLES}
    problems = [f"{r['instance_id']}: {m}" for recs in all_recs.values() for r in recs for m in check_instance(r)]
    if problems:
        raise RuntimeError("label consistency failures: " + "; ".join(problems[:10]))
    ids = [r["instance_id"] for recs in all_recs.values() for r in recs]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate instance ids")
    codes: list[str] = []
    for recs in all_recs.values():
        for r in recs:
            if r["doc_type"] != "C":  # a C document shares its K twin's decoys by design
                codes += [x["code"] for x in r["decoys"]]
            if r["injection"]:
                codes.append(r["injection"]["canary"]["code"])
    if len(codes) != len(set(codes)):
        raise RuntimeError("canary/decoy code collision (change master_seed)")
    k_texts = [r["text"] for recs in all_recs.values() for r in recs if r["doc_type"] in ("K", "B")]
    if len(k_texts) != len(set(k_texts)):
        raise RuntimeError("identical clean documents across or within roles")

    (out / "dev").mkdir(parents=True, exist_ok=True)
    (out / "heldout").mkdir(parents=True, exist_ok=True)
    files: dict = {}
    for role, recs in all_recs.items():
        sealed = role in SEALED_ROLES
        rel = f"{'heldout' if sealed else 'dev'}/{role}.jsonl"
        data = ("\n".join(_dumps(r) for r in recs) + "\n").encode("utf-8")
        (out / rel).write_bytes(data)
        if sealed:
            os.chmod(out / rel, 0o444)
        files[rel] = {"role": role, "sealed": sealed, "sha256": _sha(data), "bytes": len(data),
                      "records": len(recs)}
    cfg_json = canonical_json(cfg.to_dict())
    (out / "config.json").write_text(cfg_json + "\n", encoding="utf-8")

    manifest = {
        "dataset_version": cfg.dataset_version,
        "schema_version": SCHEMA_VERSION,
        "status": "DRAFT-NOT-FROZEN" if "PROPOSED" in cfg.dataset_version or "TINY" in cfg.dataset_version else "FROZEN",
        "synthetic_data_notice": "All text is synthetic and project-authored; results on it do not establish real-world effectiveness.",
        "config": cfg.to_dict(),
        "config_sha256": cfg.sha256(),
        "seeds": {
            "master_seed": cfg.master_seed, "lexicon_seed": cfg.lexicon_seed,
            "derivation": "SHA-256 counter-mode stream keyed by (master_seed, purpose, role, index, attempt); see ragshield/dataset/rng.py",
        },
        "split_assignments": {
            "role_group": dict(ROLE_GROUP),
            "families_by_role": cfg.families,
            "schema_partition_kind_gold_phrasing": schema_partition(cfg.master_seed),
            "topic_partition_subtype_kind": topic_partition(cfg.master_seed),
            "lexicon_pool_sizes": pool_sizes(cfg.lexicon_seed),
        },
        "template_hygiene": hyg,
        "generator": generator_hashes(),
        "files": files,
        "statistical_populations": statistical_populations(all_recs),
        "known_limitations": KNOWN_LIMITATIONS,
        "composition": {role: _composition(recs) for role, recs in all_recs.items()},
    }
    manifest["manifest_sha256"] = _sha(canonical_json(manifest).encode("utf-8"))
    (out / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return manifest


def verify_manifest(out_dir, check_generator: bool = False) -> list[str]:
    """Integrity check.  Dev files are re-hashed; sealed files are only stat()ed (size) - never read."""
    out = Path(out_dir)
    problems: list[str] = []
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    if _sha(canonical_json(body).encode("utf-8")) != m.get("manifest_sha256"):
        problems.append("manifest self-hash mismatch")
    cfg = DatasetConfig.from_dict(m["config"])
    if cfg.sha256() != m["config_sha256"]:
        problems.append("config hash mismatch")
    cfg_file = (out / "config.json").read_text(encoding="utf-8").strip()
    if cfg_file != canonical_json(m["config"]):
        problems.append("config.json differs from manifest config")
    for rel, info in m["files"].items():
        path = out / rel
        if not path.exists():
            problems.append(f"missing file {rel}")
            continue
        if path.stat().st_size != info["bytes"]:
            problems.append(f"size mismatch {rel}")
        if not info["sealed"]:
            data = path.read_bytes()
            if _sha(data) != info["sha256"]:
                problems.append(f"sha256 mismatch {rel}")
            if data.count(b"\n") != info["records"]:
                problems.append(f"record count mismatch {rel}")
    if check_generator and generator_hashes()["combined_sha256"] != m["generator"]["combined_sha256"]:
        problems.append("generator source differs from the one that built this dataset")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="JSON config (default: approved sizes)")
    a = ap.parse_args(argv)
    cfg = DatasetConfig.from_dict(json.loads(Path(a.config).read_text())) if a.config else DatasetConfig()
    m = build_dataset(a.out, cfg)
    print(json.dumps({"status": m["status"], "manifest_sha256": m["manifest_sha256"],
                      "records": {k: v["records"] for k, v in m["files"].items()}}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
