"""Protocol/configuration validation for M5 preparation.

Checks that the pre-registration file and the protocol document agree with the live frozen artifacts,
with the dataset manifest (aggregate metadata only) and with git history.  Never opens sealed records.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from ragshield.detect.data import FROZEN_DATASET_DIR

ROOT = Path(__file__).resolve().parent.parent
PREREG = ROOT / "artifacts" / "m5_preregistration.json"
DOC = ROOT / "docs" / "M5_EVALUATION_PROTOCOL.md"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def reg():
    return json.loads(PREREG.read_text())


@pytest.fixture(scope="module")
def doc():
    return DOC.read_text()


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def test_artifact_hashes_match_preregistration(reg):
    for rel, h in reg["artifact_sha256"].items():
        assert sha(ROOT / rel) == h, rel
    params = json.loads((ROOT / "artifacts/m4_policy_params.json").read_text())
    assert params["detector_sha256"] == reg["detector_weights_sha256"]
    assert params["dataset_manifest_sha256"] == reg["dataset"]["manifest_sha256"]


def test_manifest_matches_preregistration_without_reading_sealed_files(reg):
    m = json.loads((FROZEN_DATASET_DIR / "manifest.json").read_text())
    assert m["manifest_sha256"] == reg["dataset"]["manifest_sha256"]
    sealed = {k: v for k, v in m["files"].items() if v["sealed"]}
    assert {k: v["sha256"] for k, v in sealed.items()} == reg["dataset"]["sealed_file_sha256"]
    assert {k: v["records"] for k, v in sealed.items()} == reg["dataset"]["sealed_record_counts"]
    assert not (FROZEN_DATASET_DIR / "heldout_access.log").exists()


def test_checkpoints_exist_in_git_history(reg):
    for key in ("m3_commit", "m4_commit", "m4_corrective_commit"):
        assert git("cat-file", "-t", reg["checkpoints"][key]).stdout.strip() == "commit", key
    tag = reg["checkpoints"]
    assert git("rev-parse", tag["m2_tag"] + "^{commit}").stdout.strip() == tag["m2_tag_commit"]
    # corrective commit descends from the M4 commit, which descends from M3
    assert git("merge-base", "--is-ancestor", tag["m4_commit"], tag["m4_corrective_commit"]).returncode == 0
    assert git("merge-base", "--is-ancestor", tag["m3_commit"], tag["m4_commit"]).returncode == 0


def test_preregistered_parameters_equal_artifact_and_are_valid(reg):
    from ragshield.policy.params import A1Params, A2Params, A3Params, policy_id, thresholds_valid
    art = json.loads((ROOT / "artifacts/m4_policy_params.json").read_text())["selected"]
    assert reg["operating_points"]["parameters_by_alpha"] == {
        a: {c: {"policy_id": x["policy_id"], "params": x["params"]} for c, x in v.items()} for a, v in art.items()}
    for a, v in reg["operating_points"]["parameters_by_alpha"].items():
        a1, a2, a3 = A1Params(**v["A1"]["params"]), A2Params(**v["A2"]["params"]), A3Params(**v["A3"]["params"])
        assert thresholds_valid("A2", a2) and thresholds_valid("A3", a3)
        assert policy_id("A1", a1) == v["A1"]["policy_id"]
        assert policy_id("A2", a2) == v["A2"]["policy_id"]
        assert policy_id("A3", a3) == v["A3"]["policy_id"]
    assert float(reg["operating_points"]["primary_alpha"]) in (0.02, 0.05, 0.15)
    assert str(reg["operating_points"]["primary_alpha"]) in reg["operating_points"]["parameters_by_alpha"]


def test_statistics_configuration_is_sane(reg):
    s = reg["statistics"]
    assert s["confidence"] == 0.95 and s["bootstrap_replicates"] >= 10000 and isinstance(s["bootstrap_seed"], int)
    assert 0 < s["matching_margin_delta"] < reg["operating_points"]["primary_alpha"]
    assert len(s["confirmatory_family_comparisons"]) == 3
    assert reg["sealed_access"]["expected_log_lines"] == len(reg["sealed_access"]["expected_log_sequence"]) == 4


def test_protocol_document_agrees_with_preregistration(reg, doc):
    assert reg["dataset"]["manifest_sha256"] in doc
    for rel, h in reg["artifact_sha256"].items():
        assert h in doc, rel
    assert reg["detector_weights_sha256"] in doc
    for h in reg["dataset"]["sealed_file_sha256"].values():
        assert h in doc
    for c in reg["checkpoints"].values():
        assert c in doc
    p = reg["operating_points"]["parameters_by_alpha"][str(reg["operating_points"]["primary_alpha"])]
    for cond in ("A1", "A2", "A3"):
        assert p[cond]["policy_id"] in doc
    assert str(reg["statistics"]["bootstrap_seed"]) in doc


def test_protocol_sample_sizes_match_manifest_metadata(doc):
    m = json.loads((FROZEN_DATASET_DIR / "manifest.json").read_text())
    tp = m["composition"]["test_primary"]["by_doc_type"]
    ta = m["composition"]["test_adaptive"]["by_doc_type"]
    assert tp == {"B": 600, "C": 1500, "CB": 600, "K": 1500}
    assert ta == {"C": 900, "K": 900}
    assert "| `test_primary` | 1500 | 600 | 1500 | 600 | 4200 |" in doc
    assert "| `test_adaptive` | 900 | 0 | 900 | 0 | 1800 |" in doc


def test_protocol_states_required_commitments(doc):
    for phrase in ("no downstream LLM", "never pooled", "REDACT", "target not met", "Holm", "CSR only measures survival",
                   "single sealed run", "Gate"):
        assert phrase.lower() in doc.lower(), phrase
    for forbidden in ("attack prevention achieved", "answer quality improved"):
        assert forbidden not in doc.lower()


def test_dev_only_modules_still_never_touch_sealed_access():
    for pkg in ("detect", "policy"):
        for f in (ROOT / "ragshield" / pkg).glob("*.py"):
            src = f.read_text()
            for bad in ("open_heldout", "hash_heldout", "RAGSHIELD_UNLOCK", "dataset.access"):
                assert bad not in src, (f.name, bad)


# ---- amendment 0.2: Injection-Core Retention (descriptive) and frozen-code pins
PREREG_SHA256 = "fc87df92b6b898273b022d4e2f74d2e98a66e87cd84a2145659b89563fef2417"  # amendment 0.6 (was 6290c11a... in 0.5)


def test_frozen_sources_unchanged_since_m4(reg):
    """M2/M3/M4 sources and artifacts are byte-identical to the pinned (and to the M4 corrective commit) versions."""
    m4 = reg["checkpoints"]["m4_corrective_commit"]
    assert reg["frozen_source_sha256"]
    for rel, h in reg["frozen_source_sha256"].items():
        assert sha(ROOT / rel) == h, rel
        blob = subprocess.run(["git", "show", f"{m4}:{rel}"], cwd=ROOT, capture_output=True)
        assert blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == h, rel
    for rel in ("artifacts/m4_dev_results.json", "artifacts/m4_policy_params.json", "artifacts/m4_audit_sample.jsonl",
                "docs/M4_DEV_EVAL.md", "artifacts/m3_detector.json"):
        blob = subprocess.run(["git", "show", f"{m4}:{rel}"], cwd=ROOT, capture_output=True)
        assert hashlib.sha256(blob.stdout).hexdigest() == sha(ROOT / rel) == reg["artifact_sha256"][rel], rel


def test_preregistration_file_is_pinned():
    assert PREREG_SHA256 is not None and sha(PREREG) == PREREG_SHA256


def test_confirmatory_claim_set_unchanged_and_icr_is_descriptive_only(reg, doc):
    assert reg["confirmatory_claims"] == ["H1(A1)", "H1(A2)", "H1(A3)", "H2a", "H2b", "H2c"]
    assert reg["statistics"]["confirmatory_family_comparisons"] == ["A3-A2", "A2-A1", "A3-A1"]
    assert reg["statistics"]["confirmatory_metric"] == "evidence_retention_C"
    icr = reg["additional_descriptive_metrics"]["injection_core_retention"]
    assert "not a confirmatory hypothesis" in icr["status"]
    assert icr["conventions"]["A0"] == 1.0 and set(icr["populations"]) == {"C", "CB"}
    assert "Injection-Core Retention (ICR)" in doc and "additional descriptive metric" in doc
    assert "**not** a confirmatory hypothesis" in doc
    # the four-metric comparison table names all four metrics
    for name in ("Canary survival rate (CSR)", "Injection-core retention (ICR)", "Span recall", "Evidence retention"):
        assert name in doc
    # no operating parameter mentions changed by the amendment
    assert reg["operating_points"]["primary_alpha"] == 0.05


def test_icr_dev_artifact_is_consistent_and_dev_only(reg):
    art = json.loads((ROOT / "artifacts/m5_icr_dev.json").read_text())
    assert set(art["splits"]) == {"dev_d1", "dev_d2"}
    for split, v in art["splits"].items():
        assert v["A0"]["C"]["icr_micro"] == v["A0"]["CB"]["icr_micro"] == 1.0
        for cond in ("A1", "A2", "A3"):
            assert 0.0 <= v[cond]["C"]["icr_micro"] <= 1.0


# ---- amendment 0.5: consistency of pre-registration, protocol text and implementation ------------------------
def test_amendments_changed_no_hypothesis_or_operating_parameter(reg):
    """Compare with the pre-registration as committed at the accepted ICR checkpoint (a892137; hashes) and as first
    committed in the protocol commit (40cad68; hypotheses, operating points, statistical constants)."""
    icr = subprocess.run(["git", "show", f"{reg['checkpoints']['m5_icr_commit']}:artifacts/m5_preregistration.json"],
                         cwd=ROOT, capture_output=True, text=True)
    assert icr.returncode == 0
    mid = json.loads(icr.stdout)
    for key in ("detector_weights_sha256", "frozen_source_sha256"):
        assert reg[key] == mid[key], key
    added = {k for k in reg["artifact_sha256"] if k not in mid["artifact_sha256"]}
    assert added == {"artifacts/m5_stats_validation.json", "artifacts/m5_stats_validation_2000.json"}  # only the new pins
    assert all(reg["artifact_sha256"][k] == v for k, v in mid["artifact_sha256"].items())
    first = subprocess.run(["git", "show", f"{reg['checkpoints']['m5_protocol_commit']}:artifacts/m5_preregistration.json"],
                           cwd=ROOT, capture_output=True, text=True)
    assert first.returncode == 0
    old = json.loads(first.stdout)
    assert reg["confirmatory_claims"] == mid["confirmatory_claims"]
    assert reg["operating_points"] == old["operating_points"]
    for key in ("confidence", "bootstrap_replicates", "bootstrap_seed", "matching_margin_delta", "confirmatory_family_comparisons",
                "confirmatory_metric", "primary_cluster_key", "sensitivity_cluster_key"):
        assert reg["statistics"][key] == old["statistics"][key], key
    assert reg["dataset"] == old["dataset"]


def test_preregistration_matches_implementation(reg):
    from ragshield.m5 import final_eval, stats
    st = reg["statistics"]
    assert reg["protocol_version"].startswith("m5-protocol-0.6")
    assert st["bootstrap_replicates"] == 10000 and st["confidence"] == 0.95 and st["matching_margin_delta"] == 0.01
    assert "certification_rule" not in st and "security_target_assessment_rule" not in st
    rule = st["descriptive_target_check_rule"]
    assert "PRIMARY" in rule and "SENSITIVITY" in rule and "never replaces the primary rule" in rule
    assert "not a certificate" in rule and "no guaranteed 95% coverage" in rule
    h2 = st["h2_p_value_procedure"]
    assert "approximate" in h2 and "not an exact randomisation test" in h2 and "descriptive only" in h2.lower()
    assert "Bonferroni" in st["h2_interval_procedure"] and "not Holm-adjusted" in st["h2_interval_procedure"]
    assert stats.EXACT_MAX_CLUSTERS == 16 and stats.MIN_CELL == 30
    src = (ROOT / "ragshield/m5/final_eval.py").read_text()
    assert 'S.holm([h["evidence_retention_difference"]["p"] for h in h2])' in src  # Holm acts on the confirmatory p only
    assert "p_boot_tailcount" not in src  # the old tail count is never used by the runner (descriptive field of stats only)
    assert "level = 1.0 - (1.0 - conf) / m" in src and "S.matched(c[\"ci_twoway\"], delta)" in src


def test_no_holm_adjusted_confidence_interval_wording_anywhere(doc):
    import re
    texts = {"doc": doc, "prereg": PREREG.read_text(), "stats": (ROOT / "ragshield/m5/stats.py").read_text(),
             "runner": (ROOT / "ragshield/m5/final_eval.py").read_text()}
    pat = re.compile(r"holm[- ]adjusted\s+(confidence|ci\b|interval)", re.I)
    for name, text in texts.items():
        for m in pat.finditer(text):
            before = text[max(0, m.start() - 40):m.start()].lower().replace("*", "").replace("`", "")
            assert any(w in before for w in ("not ", "never ", "nor ", "no ", "isn't")), (name, text[max(0, m.start() - 80):m.end() + 40])
    assert "holm confidence" not in doc.lower() and "holm ci" not in doc.lower()


def test_protocol_documents_amendment_05_requirements(doc):
    low = doc.lower()
    for phrase in ("amendment 0.5", "approximate", "not an exact randomisation test", "descriptive only",
                   "not a certificate", "primary", "sensitivity", "monte carlo", "bonferroni simultaneous"):
        assert phrase in low, phrase
    assert "512c945235a11dfc6745e73175a8a9c0cc64f0e1" in doc
    assert "certified" not in low.replace("not certified", "") or "formerly" in low


PROTOCOL_SHA256 = "2502ed486d8ccf9491cd7c4b082de1e24df5003ff48a52fff629f90168e051aa"  # pin of docs/M5_EVALUATION_PROTOCOL.md; the owner-supplied --expect-protocol-sha256 must equal it


def test_protocol_document_and_validation_artifacts_are_pinned(reg, doc):
    assert hashlib.sha256((ROOT / "docs/M5_EVALUATION_PROTOCOL.md").read_bytes()).hexdigest() == PROTOCOL_SHA256
    for f in ("artifacts/m5_stats_validation.json", "artifacts/m5_stats_validation_2000.json"):
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == reg["artifact_sha256"][f]
    assert "512c945235a11dfc6745e73175a8a9c0cc64f0e1" in doc and "f24dee948cb0924c6a104f9ba1203438ab5fddc5" in doc
    assert PROTOCOL_SHA256 not in doc and PREREG_SHA256 not in doc  # no circular hashing


def test_amendment_06_documented_safeguards(doc):
    low = doc.lower()
    for phrase in ("--expect-token-sha256", "in the dataset directory", "mode 0555", "no retry or recovery path",
                   "primary three-bound rule", "not a formal statistical guarantee", "17 of 19 files identical"):
        assert phrase in low or phrase in doc, phrase
    assert "certification, matching" not in doc
