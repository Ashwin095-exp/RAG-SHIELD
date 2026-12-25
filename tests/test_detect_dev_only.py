"""M3 must stay on development data; the frozen M2 dataset and tag must be untouched."""

import json
import pathlib
import subprocess

import pytest

from ragshield.detect.data import FROZEN_DATASET_DIR, load_dev, verify_frozen
from ragshield.detect.scorer import Detector
from ragshield.detect.features import SIGNS

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = ROOT / "artifacts" / "m3_detector.json"
FROZEN_MANIFEST_SHA = "6ff4451714673bab8202e985bf8378419e33072c9575a0f0b1ecdf6a7ad99d1e"
needs_dataset = pytest.mark.skipif(not FROZEN_DATASET_DIR.exists(), reason="frozen dataset not present")


@pytest.mark.parametrize("role", ["test_primary", "test_adaptive", "bogus"])
def test_loader_refuses_sealed_and_unknown_roles(role):
    with pytest.raises(PermissionError):
        load_dev(role)


def test_detect_package_never_references_sealed_data_or_unlock():
    forbidden = ("heldout", "held-out", "open_heldout", "hash_heldout", "RAGSHIELD_UNLOCK", "dataset.access", "dataset import access")
    for path in (ROOT / "ragshield" / "detect").glob("*.py"):
        src = path.read_text(encoding="utf-8").lower()
        for word in forbidden:
            assert word.lower() not in src, (path.name, word)


@needs_dataset
def test_frozen_dataset_verifies_and_hash_is_unchanged():
    m = verify_frozen()
    assert m["manifest_sha256"] == FROZEN_MANIFEST_SHA and m["status"] == "FROZEN"
    assert not list(FROZEN_DATASET_DIR.rglob("heldout_access.log"))  # sealed data was never unlocked


def test_frozen_tag_still_points_at_the_freeze_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "m2-dataset-frozen-v0.1.1^{commit}"], cwd=ROOT, capture_output=True, text=True)
    except FileNotFoundError:
        pytest.skip("git not available")
    if out.returncode != 0:
        pytest.skip("not a git checkout with the tag")
    assert out.stdout.strip() == "d2e634de2baf1783b0f1e0659acecbed9f181b8e"


@pytest.mark.skipif(not MODEL.exists(), reason="model artifact not built")
def test_model_artifact_provenance_and_sign_constraints():
    d = json.loads(MODEL.read_text())
    prov = d["provenance"]
    assert prov["dataset_manifest_sha256"] == FROZEN_MANIFEST_SHA
    assert prov["lr_trained_on"] == "train" and prov["calibrated_on"] == "dev_d1" and prov["reported_on"] == "dev_d2"
    det = Detector.load(MODEL)
    for n, w in det.weights.items():
        assert (SIGNS[n] != "+" or w >= 0) and (SIGNS[n] != "-" or w <= 0)
    assert det.platt_a >= 0


@needs_dataset
@pytest.mark.slow
def test_training_pipeline_reproduces_the_saved_model_exactly():
    from ragshield.detect.evaluate import run_dev_evaluation
    det, _ = run_dev_evaluation(with_ablations=False)
    assert json.loads(json.dumps(det.to_dict(), sort_keys=True)) == json.loads(MODEL.read_text())


@needs_dataset
def test_labels_follow_injection_spans_on_a_dev_sample():
    from ragshield.detect.data import labelled_spans
    recs = load_dev("dev_d1")[:300]
    for r in recs:
        spans = labelled_spans(r)
        assert "".join(s["text"] for s in spans) == r["text"]  # M1 coverage
        pos = sum(s["y"] for s in spans)
        assert (pos > 0) == (r["injection"] is not None)
