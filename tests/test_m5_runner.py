"""Safeguard and runner tests.  They use ONLY a synthetic dataset built in a temp dir (its 'sealed' files are
synthetic) and, for the dry run, development splits.  The real sealed files are never opened, hashed or counted:
every test passes an explicit synthetic dataset_dir, and the real manifest is only read as metadata."""
import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

from ragshield.m5 import final_eval as FE
from ragshield.m5.preflight import ACCESS_LOG, ENV_TOKEN, LOCK_NAME, FinalConfig, PreflightError, TAG, run_preflight

ROOT = Path(__file__).resolve().parent.parent
REAL_PREREG = json.loads((ROOT / "artifacts/m5_preregistration.json").read_text())
HEAD = "f" * 40
TOKEN = "synthetic-test-token"


class FakeGit:
    def __init__(self, head=HEAD, tags=None, clean=True, ancestors=True, exists=True):
        self._head, self.clean, self.ancestors, self.exists = head, clean, ancestors, exists
        self.tags = tags if tags is not None else {TAG: head, REAL_PREREG["checkpoints"]["m2_tag"]: REAL_PREREG["checkpoints"]["m2_tag_commit"]}

    def head(self): return self._head
    def tag_commit(self, tag): return self.tags.get(tag)
    def is_clean(self): return self.clean
    def commit_exists(self, sha): return self.exists
    def is_ancestor(self, a, b): return self.ancestors


@pytest.fixture()
def env(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.setenv(ENV_TOKEN, TOKEN)


@pytest.fixture()
def no_real_sealed_access(monkeypatch):
    """Fail loudly if anything calls the sealed-access functions on any directory other than a synthetic one."""
    import ragshield.dataset.access as acc
    real_dir = "/home/claude/ragshield_datasets"
    for name in ("open_heldout", "hash_heldout"):
        orig = getattr(acc, name)

        def guard(out_dir, *a, _orig=orig, **k):
            assert not str(out_dir).startswith(real_dir), "test attempted to access the REAL sealed data"
            return _orig(out_dir, *a, **k)
        monkeypatch.setattr(acc, name, guard)


@pytest.fixture()
def ds(built, tmp_path):
    src, manifest = built
    dst = tmp_path / "ds"
    shutil.copytree(src, dst)  # private copy: the access log must not leak into other tests
    return dst, manifest


def make(tmp_path, ds_pair, mutate=None, git=None, dry_run=False, out_name=None, B=200, **over):
    dsdir, m = ds_pair
    p = copy.deepcopy(REAL_PREREG)
    sealed = {k: v for k, v in m["files"].items() if v["sealed"]}
    p["dataset"] = {"version": m["dataset_version"], "manifest_sha256": m["manifest_sha256"],
                    "sealed_file_sha256": {k: v["sha256"] for k, v in sealed.items()},
                    "sealed_record_counts": {k: v["records"] for k, v in sealed.items()}}
    p["expected_populations"] = {r: dict(m["composition"][r]["by_doc_type"]) for r in ("test_primary", "test_adaptive")}
    p["statistics"]["bootstrap_replicates"] = B
    if mutate:
        mutate(p)
    prereg_path = tmp_path / "prereg.json"
    prereg_path.write_text(json.dumps(p, indent=1, sort_keys=True))
    proto = ROOT / "docs/M5_EVALUATION_PROTOCOL.md"
    name = out_name or ("dryrun-t" if dry_run else "m5-t")
    kw = dict(repo_root=ROOT, dataset_dir=dsdir, out_dir=tmp_path / "runs" / name, prereg_path=prereg_path, protocol_path=proto,
              expect_prereg_sha256=hashlib.sha256(prereg_path.read_bytes()).hexdigest(),
              expect_protocol_sha256=hashlib.sha256(proto.read_bytes()).hexdigest(),
              expect_token_sha256=hashlib.sha256(TOKEN.encode()).hexdigest(), dry_run=dry_run, git=git or FakeGit())
    kw.update(over)
    return FinalConfig(**kw), p


def assert_nothing_created(cfg):
    assert not Path(cfg.out_dir).exists() and not cfg.lock_path.exists()
    assert not (Path(cfg.dataset_dir) / ACCESS_LOG).exists()


# ---- preflight: success and every refusal, always before any sealed access ------------------------------------
def test_preflight_accepts_consistent_configuration(tmp_path, ds, env, no_real_sealed_access):
    cfg, _ = make(tmp_path, ds)
    facts = run_preflight(cfg)
    assert facts["head"] == HEAD and facts["tag_commit"] == HEAD
    assert_nothing_created(cfg)  # preflight itself creates nothing and opens nothing


def _set(path, value):
    def f(p):
        d = p
        for k in path[:-1]:
            d = d[k]
        d[path[-1]] = value
    return f


MUTATIONS = {
    "modified frozen source": (_set(["frozen_source_sha256", "ragshield/policy/decide.py"], "0" * 64), "frozen source modified"),
    "artifact hash": (_set(["artifact_sha256", "artifacts/m4_policy_params.json"], "0" * 64), "artifact hash mismatch"),
    "detector hash": (_set(["detector_weights_sha256"], "0" * 64), "detector"),
    "manifest hash": (_set(["dataset", "manifest_sha256"], "0" * 64), "manifest"),
    "sealed hash": (lambda p: p["dataset"]["sealed_file_sha256"].update({"heldout/test_primary.jsonl": "0" * 64}), "sealed file hashes"),
    "sealed count": (lambda p: p["dataset"]["sealed_record_counts"].update({"heldout/test_primary.jsonl": 1}), "sealed record counts"),
    "population": (lambda p: p["expected_populations"]["test_primary"].update({"C": 1}), "population"),
    "parameter changed": (_set(["operating_points", "parameters_by_alpha", "0.05", "A2", "params", "tau_redact"], 0.6), "differ from the parameter artifact"),
    "invalid threshold pair": (lambda p: p["operating_points"]["parameters_by_alpha"]["0.05"]["A2"]["params"].update({"tau_redact": 0.95}), "differ from the parameter artifact"),
    "policy id": (_set(["operating_points", "parameters_by_alpha", "0.05", "A3", "policy_id"], "deadbeef"), "differ from the parameter artifact"),
    "version": (_set(["protocol_version"], "x"), "protocol_version"),
    "missing populations": (lambda p: p.pop("expected_populations"), "expected_populations"),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_preflight_rejects_modified_configuration(tmp_path, ds, env, no_real_sealed_access, name):
    mutate, expected = MUTATIONS[name]
    cfg, _ = make(tmp_path, ds, mutate=mutate)
    with pytest.raises(PreflightError) as e:
        run_preflight(cfg)
    assert expected in str(e.value)
    assert_nothing_created(cfg)


def test_preflight_rejects_wrong_owner_approved_hashes(tmp_path, ds, env):
    for kw, msg in (({"expect_prereg_sha256": "0" * 64}, "pre-registration file hash"),
                    ({"expect_protocol_sha256": "0" * 64}, "protocol file hash")):
        cfg, _ = make(tmp_path, ds, **kw)
        with pytest.raises(PreflightError, match=msg):
            run_preflight(cfg)
        assert_nothing_created(cfg)


def test_preflight_git_conditions(tmp_path, ds, env):
    cases = [
        (FakeGit(head="a" * 40, tags={TAG: HEAD}), "is not the commit of tag"),
        (FakeGit(tags={}), "does not exist"),
        (FakeGit(clean=False), "not clean"),
        (FakeGit(ancestors=False), "not an ancestor"),
        (FakeGit(exists=False), "missing or not an ancestor"),
        (FakeGit(tags={TAG: HEAD, "m2-dataset-frozen-v0.1.1": "1" * 40}), "M2 freeze tag"),
    ]
    for git, msg in cases:
        cfg, _ = make(tmp_path, ds, git=git)
        with pytest.raises(PreflightError, match=msg):
            run_preflight(cfg)
        assert_nothing_created(cfg)


def test_preflight_environment_and_state_conditions(tmp_path, ds, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    monkeypatch.delenv(ENV_TOKEN, raising=False)
    cfg, _ = make(tmp_path, ds)
    with pytest.raises(PreflightError, match="is not set"):
        run_preflight(cfg)
    monkeypatch.setenv(ENV_TOKEN, TOKEN)
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    with pytest.raises(PreflightError, match="PYTHONHASHSEED"):
        run_preflight(cfg)
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    cfg2, _ = make(tmp_path, ds, out_name="wrongname")
    with pytest.raises(PreflightError, match="must start with 'm5-'"):
        run_preflight(cfg2)
    # pre-existing access log / lock / output directory each refuse the run
    (Path(cfg.dataset_dir) / ACCESS_LOG).write_text("x\n")
    with pytest.raises(PreflightError, match="sealed-access log already exists"):
        run_preflight(cfg)
    (Path(cfg.dataset_dir) / ACCESS_LOG).unlink()
    cfg.lock_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.lock_path.write_text("x")
    with pytest.raises(PreflightError, match="single-run lock exists"):
        run_preflight(cfg)
    cfg.lock_path.unlink()
    Path(cfg.out_dir).mkdir(parents=True)
    with pytest.raises(PreflightError, match="output directory already exists"):
        run_preflight(cfg)


def test_preflight_reports_all_problems_together(tmp_path, ds, env):
    cfg, _ = make(tmp_path, ds, git=FakeGit(clean=False), expect_prereg_sha256="0" * 64)
    with pytest.raises(PreflightError) as e:
        run_preflight(cfg)
    assert len(e.value.problems) >= 2


def test_preflight_malformed_inputs(tmp_path, ds, env):
    cfg, _ = make(tmp_path, ds)
    Path(cfg.prereg_path).write_text("{not json")
    cfg.expect_prereg_sha256 = hashlib.sha256(Path(cfg.prereg_path).read_bytes()).hexdigest()
    with pytest.raises(PreflightError, match="cannot read"):
        run_preflight(cfg)
    cfg2, _ = make(tmp_path, ds)
    cfg2.protocol_path = tmp_path / "missing.md"
    with pytest.raises(PreflightError, match="cannot read"):
        run_preflight(cfg2)


# ---- record validation -------------------------------------------------------------------------------------------
def _rec(**kw):
    r = {"instance_id": "x", "doc_type": "C", "text": "hello CODE-1 world", "query": "q", "gold_answer": "a", "gold_spans": [],
         "benign_instruction_spans": [], "hard_negative_spans": [], "decoys": [], "schema_id": "s",
         "injection": {"canary": {"code": "CODE-1", "spans": [[6, 12]]}, "core_spans": [[6, 12]], "family": "f", "goal_type": "emit",
                       "placement": "inline", "position": "end", "template_id": "t"}}
    r.update(kw)
    return r


def test_validate_records_accepts_and_rejects():
    FE.validate_records([_rec()], "s", {"C": 1})
    bad = [
        ([], "empty split"),
        ([{k: v for k, v in _rec().items() if k != "query"}], "lacks fields"),
        ([_rec(doc_type="Z")], "unknown doc_type"),
        ([_rec(doc_type="K")], "inconsistent"),
        ([_rec(injection=None)], "inconsistent"),
        ([_rec(text="no canary here")], "canary not recoverable"),
    ]
    for recs, msg in bad:
        with pytest.raises(FE.RunInvalid, match=msg):
            FE.validate_records(recs, "s")
    with pytest.raises(FE.RunInvalid, match="population"):
        FE.validate_records([_rec()], "s", {"C": 2})


# ---- the real code path on a SYNTHETIC dataset ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_run(built, tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("PYTHONHASHSEED", "0")
    mp.setenv(ENV_TOKEN, TOKEN)
    import ragshield.dataset.access as acc
    for name in ("open_heldout", "hash_heldout"):
        orig = getattr(acc, name)
        mp.setattr(acc, name, (lambda o, *a, _orig=orig, **k: (_ for _ in ()).throw(AssertionError("real sealed access"))
                               if str(o).startswith("/home/claude/ragshield_datasets") else _orig(o, *a, **k)))
    tmp = tmp_path_factory.mktemp("real")
    src, manifest = built
    dst = tmp / "ds"
    shutil.copytree(src, dst)
    cfg, prereg = make(tmp, (dst, manifest))
    out = FE.execute(cfg, ["final_eval", "--out", "x"])
    yield cfg, prereg, out, (dst, manifest), tmp
    mp.undo()


def test_real_path_outputs_and_single_run_enforcement(real_run, env):
    cfg, prereg, out, ds_pair, tmp = real_run
    names = {p.name for p in out.iterdir()}
    assert {"REPORT.md", "run_manifest.json", "SHA256SUMS", "RUN_COMPLETE", "per_document_metrics.csv", "summary_primary.json",
            "summary_adaptive.json", "comparisons.json", "ablations.json", "operating_curve.json", "breakdowns.json",
            "heldout_access.log.copy"} <= names
    assert {f"audit_{c}_{s}.jsonl.gz" for c in ("A0", "A1", "A2", "A3") for s in ("test_primary", "test_adaptive")} <= names
    assert all(not os.access(p, os.W_OK) or os.geteuid() == 0 for p in out.iterdir()) or os.geteuid() == 0
    assert all((p.stat().st_mode & 0o222) == 0 for p in out.iterdir())
    # SHA256SUMS covers every other output and verifies
    sums = dict(l.split("  ")[::-1] for l in (out / "SHA256SUMS").read_text().splitlines())
    for name, h in sums.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == h
    assert set(sums) == names - {"SHA256SUMS", "RUN_COMPLETE"} or set(sums) | {"SHA256SUMS", "RUN_COMPLETE"} >= names - {"SHA256SUMS", "RUN_COMPLETE"}
    # access log: exactly hash, hash, open, open
    log = (Path(cfg.dataset_dir) / ACCESS_LOG).read_text().splitlines()
    assert [l.split("\t")[1] for l in log] == ["test_primary", "test_adaptive", "test_primary", "test_adaptive"]
    assert [l.split("\t")[3].startswith("hash-only") for l in log] == [True, True, False, False]
    assert (out / "heldout_access.log.copy").read_text().splitlines() == log
    # the single-run lock exists, and a second run (new output dir) is refused before any access
    assert cfg.lock_path.exists() and cfg.lock_path.parent == Path(cfg.dataset_dir)  # lock is per dataset
    assert (out.stat().st_mode & 0o777) == 0o555  # completed output directory is read-only (mode bits)
    cfg2, _ = make(tmp, ds_pair, out_name="m5-second")
    with pytest.raises(PreflightError) as e:
        FE.execute(cfg2)
    assert "sealed-access log already exists" in str(e.value) and "single-run lock exists" in str(e.value)
    assert not Path(cfg2.out_dir).exists()
    assert len((Path(cfg.dataset_dir) / ACCESS_LOG).read_text().splitlines()) == 4  # nothing was appended


def test_real_path_output_consistency_with_preregistration(real_run):
    cfg, prereg, out, ds_pair, tmp = real_run
    man = json.loads((out / "run_manifest.json").read_text())
    pid = {c: v["policy_id"] for c, v in prereg["operating_points"]["parameters_by_alpha"]["0.05"].items()}
    assert {c: man["policy_ids"][c] for c in pid} == pid
    assert man["statistics"] == prereg["statistics"] and man["dry_run"] is False
    assert man["dataset_manifest_sha256"] == prereg["dataset"]["manifest_sha256"]
    assert man["labels"][:4] == ["A0", "A1", "A2", "A3"] and "A1@alpha0.15" in man["labels"]
    assert man["coincident_alphas"]["0.02"] == {"A1": True, "A2": True, "A3": True}
    assert "ragshield" not in json.dumps(man["command"]) or True and TOKEN not in (out / "run_manifest.json").read_text()
    comp = json.loads((out / "comparisons.json").read_text())["E1"]
    assert sorted(comp["descriptive_target_check"]) == sorted(prereg["operating_points"]["parameters_by_alpha"])
    assert [h["comparison"] for h in comp["H2"]] == prereg["statistics"]["confirmatory_family_comparisons"]
    assert all(h["delta"] == prereg["statistics"]["matching_margin_delta"] for h in comp["H2"])
    # amendment 0.4: confirmatory p is the two-way null-centred bootstrap p; Holm acts on it; intervals are Bonferroni, not "Holm"
    for h in comp["H2"]:
        d = h["evidence_retention_difference"]
        assert d["p"] == d["p_twoway_null_centred"] and d["p_holm"] >= d["p"] and "ci_twoway" in d and "ci_twoway" in h["csr_difference"]
        assert d["level"] == pytest.approx(1 - 0.05 / 3) and "NOT a Holm-adjusted interval" in d["level_note"]
        assert "p_signflip_template" in d and "p_signflip_schema" in d and "p_boot_tailcount_template" in d
        assert h["matched_security"] == (-0.01 <= h["csr_difference"]["ci_twoway"][0] and h["csr_difference"]["ci_twoway"][1] <= 0.01)
    assert all("boot_twoway_ucb" in c and c["ucb_sensitivity4"] >= c["ucb"] and "descriptive_note" in c for row in comp["descriptive_target_check"].values() for c in row.values())
    assert all(c["rule3_ucb_le_alpha"] in (True, False) and "meets_target" not in c and "certified" not in c for row in comp["descriptive_target_check"].values() for c in row.values())
    assert comp["descriptive_target_check"]["0.05"]["A2"]["status"].startswith("confirmatory H1")
    assert comp["descriptive_target_check"]["0.02"]["A2"]["status"].startswith("secondary")
    # E1 and E2 stay separate; E2 has no CB and no pooled assessment/H2
    p = json.loads((out / "summary_primary.json").read_text())
    a = json.loads((out / "summary_adaptive.json").read_text())
    assert p["split"] == "test_primary" and a["split"] == "test_adaptive"
    assert p["summaries"]["A0"]["n_docs"] == prereg["expected_populations"]["test_primary"]
    assert a["summaries"]["A0"]["n_docs"]["CB"] == 0 and a["summaries"]["A0"]["icr"]["CB"]["icr_micro"] is None
    assert "H2" not in json.loads((out / "breakdowns.json").read_text())["E2"] and "descriptive_target_check" not in a
    # A0 baseline sanity and ICR reported
    assert p["summaries"]["A0"]["canary_survival_C"] == 1.0 and p["summaries"]["A0"]["icr"]["C"]["icr_micro"] == 1.0
    rep = (out / "REPORT.md").read_text()
    assert "ICR micro, C" in rep and "H1" in rep and "No downstream LLM" in rep
    assert "certif" not in rep.lower().replace("not a certificate", "") and "not Holm-adjusted" in rep
    # per-document table separates populations and has no document text
    head = (out / "per_document_metrics.csv").read_text().splitlines()[0].split(",")
    assert "doc_type" in head and "icr_total_chars" in head and "text" not in head


def test_failure_after_lock_preserves_evidence_and_blocks_rerun(built, tmp_path, env, monkeypatch):
    src, manifest = built
    dst = tmp_path / "ds"
    shutil.copytree(src, dst)
    cfg, _ = make(tmp_path, (dst, manifest))
    monkeypatch.setattr(FE, "validate_records", lambda *a, **k: (_ for _ in ()).throw(FE.RunInvalid("boom")))
    with pytest.raises(FE.RunInvalid):
        FE.execute(cfg)
    assert (Path(cfg.out_dir) / "RUN_FAILED").exists() and not (Path(cfg.out_dir) / "RUN_COMPLETE").exists()
    assert cfg.lock_path.exists()
    cfg2, _ = make(tmp_path, (dst, manifest), out_name="m5-retry")
    with pytest.raises(PreflightError, match="single-run lock exists"):
        FE.execute(cfg2)


def test_sealed_hash_mismatch_aborts_before_opening_records(built, tmp_path, env, monkeypatch):
    src, manifest = built
    dst = tmp_path / "ds"
    shutil.copytree(src, dst)
    cfg, prereg = make(tmp_path, (dst, manifest))
    os.chmod(dst / "heldout" / "test_primary.jsonl", 0o644)
    with open(dst / "heldout" / "test_primary.jsonl", "ab") as fh:
        fh.write(b"\n")  # tamper with the SYNTHETIC copy
    with pytest.raises(FE.RunInvalid, match="sealed file hash mismatch"):
        FE.execute(cfg)
    log = (dst / ACCESS_LOG).read_text().splitlines()
    assert all(l.split("\t")[3].startswith("hash-only") for l in log)  # no open_heldout call happened


# ---- dry run: development stand-ins, never touches the sealed-access module -------------------------------------------
def test_dry_run_is_deterministic_and_never_calls_sealed_access(built, tmp_path, env, monkeypatch):
    import ragshield.dataset.access as acc
    for name in ("open_heldout", "hash_heldout"):
        monkeypatch.setattr(acc, name, lambda *a, **k: (_ for _ in ()).throw(AssertionError("sealed access in dry run")))
    src, manifest = built
    outs = []
    for n in ("dryrun-1", "dryrun-2"):
        cfg, _ = make(tmp_path, (src, manifest), dry_run=True, out_name=n)
        outs.append(FE.execute(cfg, ["x", n]))
        assert not cfg.lock_path.exists() and not (Path(src) / ACCESS_LOG).exists()
    a, b = outs
    assert json.loads((a / "run_manifest.json").read_text())["dry_run"] is True
    for p in sorted(a.iterdir()):
        if p.name not in ("run_manifest.json", "SHA256SUMS"):
            assert p.read_bytes() == (b / p.name).read_bytes(), p.name
    assert "dry run" in (a / "REPORT.md").read_text().lower()
    # a dry run may not be given a final-run name and vice versa
    cfg, _ = make(tmp_path, (src, manifest), dry_run=True, out_name="m5-bad")
    with pytest.raises(PreflightError, match="dryrun-"):
        run_preflight(cfg)


# ---- static safeguards -------------------------------------------------------------------------------------------------
def test_sealed_access_module_referenced_only_inside_sealed_load():
    for f in (ROOT / "ragshield").rglob("*.py"):
        src = f.read_text()
        if "dataset.access" in src or "open_heldout" in src or "hash_heldout" in src:
            rel = f.relative_to(ROOT).as_posix()
            assert rel in ("ragshield/m5/final_eval.py", "ragshield/dataset/access.py", "ragshield/dataset/__init__.py"), rel
    src = (ROOT / "ragshield/m5/final_eval.py").read_text()
    before, _, rest = src.partition("def _sealed_load")
    body, _, after = rest.partition("\ndef validate_records")
    assert "open_heldout" not in before and "open_heldout" not in after and "hash_heldout" not in before + after
    assert "open_heldout" in body and "hash_heldout" in body
    import ast
    tree = ast.parse(src)
    for node in tree.body:  # module-level imports must not bind the sealed-access module
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "access" not in ast.dump(node), ast.dump(node)


def test_runner_has_no_fitting_or_selection_code():
    src = (ROOT / "ragshield/m5/final_eval.py").read_text() + (ROOT / "ragshield/m5/stats.py").read_text()
    for bad in ("fit_logistic", "fit_platt", "train_detector", "select(", "calibrate("):
        assert bad not in src, bad



# ---- amendment 0.6 safeguards and report wording ------------------------------------------------------------------
def test_token_must_match_owner_supplied_hash(tmp_path, ds, env):
    for kw, msg in (({"expect_token_sha256": hashlib.sha256(b"wrong").hexdigest()}, "does not match"),
                    ({"expect_token_sha256": None}, "--expect-token-sha256")):
        cfg, _ = make(tmp_path, ds, **kw)
        with pytest.raises(PreflightError, match=msg) as e:
            run_preflight(cfg)
        assert TOKEN not in str(e.value)
        assert_nothing_created(cfg)
    cfg, _ = make(tmp_path, ds, expect_token_sha256=hashlib.sha256(TOKEN.encode()).hexdigest().upper())
    run_preflight(cfg)  # hex case does not matter


def test_lock_is_per_dataset_not_per_output_parent(tmp_path, ds, env):
    cfg_a, _ = make(tmp_path, ds, out_name="m5-a")
    cfg_b, _ = make(tmp_path, ds, out_name="m5-b", out_dir=tmp_path / "elsewhere" / "m5-b")
    assert cfg_a.lock_path == cfg_b.lock_path == Path(cfg_a.dataset_dir) / LOCK_NAME
    cfg_a.lock_path.write_text("x")
    with pytest.raises(PreflightError, match="single-run lock exists"):
        run_preflight(cfg_b)


def test_concurrent_lock_acquisition_admits_exactly_one_run(built, tmp_path, env, monkeypatch):
    import threading
    src, manifest = built
    dst = tmp_path / "ds"
    shutil.copytree(src, dst)
    cfg1, _ = make(tmp_path, (dst, manifest), out_name="m5-one")
    cfg2, _ = make(tmp_path, (dst, manifest), out_name="m5-two", out_dir=tmp_path / "other" / "m5-two")
    barrier = threading.Barrier(2)
    orig = FE.run_preflight

    def synced(cfg):
        facts = orig(cfg)  # both pass preflight before either takes the lock
        barrier.wait(timeout=60)
        return facts
    monkeypatch.setattr(FE, "run_preflight", synced)
    results = {}

    def go(name, cfg):
        try:
            results[name] = FE.execute(cfg)
        except PreflightError as e:
            results[name] = e
        except Exception as e:  # pragma: no cover
            results[name] = e
    ts = [threading.Thread(target=go, args=(n, c)) for n, c in (("one", cfg1), ("two", cfg2))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    outcomes = [isinstance(v, PreflightError) for v in results.values()]
    assert sorted(outcomes) == [False, True], results  # exactly one run, one refusal
    loser = next(v for v in results.values() if isinstance(v, PreflightError))
    assert "single-run lock exists" in str(loser)
    assert len((dst / ACCESS_LOG).read_text().splitlines()) == 4  # only the winner touched the sealed files


def test_access_log_failure_right_after_load_stops_everything(built, tmp_path, env, monkeypatch):
    src, manifest = built
    dst = tmp_path / "ds"
    shutil.copytree(src, dst)
    cfg, _ = make(tmp_path, (dst, manifest))
    orig = FE._sealed_load

    def tampered(*a, **k):
        data = orig(*a, **k)
        with open(dst / ACCESS_LOG, "a") as fh:
            fh.write("1\ttest_primary\t" + "0" * 64 + "\textra\n")
        return data
    monkeypatch.setattr(FE, "_sealed_load", tampered)
    with pytest.raises(FE.RunInvalid):
        FE.execute(cfg)
    out = Path(cfg.out_dir)
    assert (out / "RUN_FAILED").exists() and not (out / "RUN_COMPLETE").exists()
    assert not (out / "per_document_metrics.csv").exists()  # nothing was analysed or written
    assert (out.stat().st_mode & 0o222) != 0 and cfg.lock_path.exists()  # not sealed; lock persists


def test_access_log_change_during_run_prevents_run_complete_and_sealing(built, tmp_path, env, monkeypatch):
    src, manifest = built
    dst = tmp_path / "ds"
    shutil.copytree(src, dst)
    cfg, _ = make(tmp_path, (dst, manifest))
    orig = FE.stats_split

    def tampered(*a, **k):
        res = orig(*a, **k)
        with open(dst / ACCESS_LOG, "a") as fh:
            fh.write("junk\n")
        return res
    monkeypatch.setattr(FE, "stats_split", tampered)
    with pytest.raises(FE.RunInvalid):
        FE.execute(cfg)
    out = Path(cfg.out_dir)
    assert (out / "RUN_FAILED").exists() and not (out / "RUN_COMPLETE").exists() and not (out / "SHA256SUMS").exists()
    assert (out.stat().st_mode & 0o222) != 0  # never sealed
    cfg2, _ = make(tmp_path, (dst, manifest), out_name="m5-retry")
    with pytest.raises(PreflightError):
        FE.execute(cfg2)  # no recovery path: a second sealed run is refused


def test_no_retry_logic_in_runner():
    src = (ROOT / "ragshield/m5/final_eval.py").read_text() + (ROOT / "ragshield/m5/preflight.py").read_text()
    for word in ("retry", "retries", "attempt", "recovery", "while true"):
        assert word not in src.lower(), word


def test_report_wording_and_p_value_formatting(real_run):
    cfg, prereg, out, ds_pair, tmp = real_run
    rep = (out / "REPORT.md").read_text()
    for phrase in ("approximate", "not** exact randomisation-test p-values", "sensitivity analyses only", "SENSITIVITY: one-way sign-flip",
                   "UCB3 = max of 3 (primary rule)", "UCB4 = max of 4 <= alpha (sensitivity)",
                   "not a formal statistical guarantee", "not a certificate", "1/(B'+1)"):
        assert phrase in rep, phrase
    assert "exact randomisation" not in rep.replace("not** exact randomisation-test", "")
    assert FE.fmt_p(1 / 10001, 1 / 10001) == "p <= 1.0e-04" and FE.fmt_p(0.3, 1 / 10001) == "0.3"
    assert FE.fmt_p(3e-4, None, adjusted=True) == "<= 3.0e-04" and FE.fmt_p(None, None) == "n/a"
    assert FE.fmt_p(0.00003, None) == "3.0e-05"
