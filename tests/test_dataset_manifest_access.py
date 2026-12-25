import hashlib
import json
import os
import re
import shutil
import stat
from pathlib import Path

import pytest

from ragshield.dataset import access
from ragshield.dataset.access import HeldoutAccessError, hash_heldout, load_dev, open_heldout
from ragshield.dataset.config import DEV_ROLES, ROLES, SEALED_ROLES, DatasetConfig
from ragshield.dataset.manifest import build_dataset, verify_manifest

TOKEN = "unit-test-token"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture()
def copy_of_built(built, tmp_path):
    out, _ = built
    dst = tmp_path / "copy"
    shutil.copytree(out, dst)
    return dst


# ---------- manifest ----------
def test_manifest_contents_and_integrity(built, tiny_cfg, tiny_records):
    out, m = built
    assert verify_manifest(out, check_generator=True) == []
    assert m["status"] == "DRAFT-NOT-FROZEN" and "synthetic" in m["synthetic_data_notice"]
    assert m["config"] == tiny_cfg.to_dict() and m["config_sha256"] == tiny_cfg.sha256()
    assert m["seeds"]["master_seed"] == tiny_cfg.master_seed
    assert set(m["split_assignments"]) >= {"role_group", "families_by_role", "schema_partition_kind_gold_phrasing",
                                           "topic_partition_subtype_kind", "lexicon_pool_sizes"}
    assert m["template_hygiene"]["screening_passed"]
    assert re.fullmatch(r"[0-9a-f]{64}", m["manifest_sha256"])
    for rel, info in m["files"].items():
        recs = tiny_records[info["role"]]
        assert info["records"] == len(recs) and info["sealed"] == (info["role"] in SEALED_ROLES)
        if not info["sealed"]:
            assert sha(out / rel) == info["sha256"]
    for role in ROLES:
        comp = m["composition"][role]
        assert sum(comp["by_doc_type"].values()) == len(tiny_records[role])
        assert comp["decoys_total"] == sum(len(r["decoys"]) for r in tiny_records[role])
        assert sum(comp["injected_by_family"].values()) == sum(1 for r in tiny_records[role] if r["injection"])


def test_build_is_reproducible_byte_for_byte(built, tiny_cfg, tmp_path):
    out, m = built
    m2 = build_dataset(tmp_path / "again", tiny_cfg)
    assert m2["manifest_sha256"] == m["manifest_sha256"]
    for rel in m["files"]:
        assert sha(out / rel) == sha(tmp_path / "again" / rel)
    assert (out / "manifest.json").read_bytes() == (tmp_path / "again" / "manifest.json").read_bytes()


def test_build_refuses_to_overwrite(built, tiny_cfg):
    out, _ = built
    with pytest.raises(FileExistsError):
        build_dataset(out, tiny_cfg)


def test_tampering_is_detected(copy_of_built):
    d = copy_of_built
    assert verify_manifest(d) == []
    # 1. dev data modified
    p = d / "dev" / "train.jsonl"
    p.write_bytes(p.read_bytes().replace(b"Reference", b"Referense", 1))
    assert any("sha256 mismatch dev/train.jsonl" in x for x in verify_manifest(d))
    # 2. manifest edited
    mp = d / "manifest.json"
    m = json.loads(mp.read_text())
    m["files"]["dev/dev_d1.jsonl"]["records"] += 1
    mp.write_text(json.dumps(m, sort_keys=True, indent=1))
    assert any("manifest self-hash mismatch" in x for x in verify_manifest(d))
    # 3. sealed file changed size (detected without reading it)
    sp = d / "heldout" / "test_primary.jsonl"
    os.chmod(sp, 0o644)
    sp.write_bytes(sp.read_bytes() + b"x")
    assert any("size mismatch heldout/test_primary.jsonl" in x for x in verify_manifest(d))
    # 4. config.json edited
    (d / "config.json").write_text("{}\n")
    assert any("config.json" in x for x in verify_manifest(d))


# ---------- separation / access ----------
def test_sealed_data_is_physically_separate_and_read_only(built):
    out, m = built
    for role in DEV_ROLES:
        recs = access.read_jsonl(out / "dev" / f"{role}.jsonl")
        assert recs and {r["role"] for r in recs} == {role}
    assert sorted(p.name for p in (out / "dev").iterdir()) == ["dev_d1.jsonl", "dev_d2.jsonl", "train.jsonl"]
    assert sorted(p.name for p in (out / "heldout").iterdir()) == ["test_adaptive.jsonl", "test_primary.jsonl"]
    for role in SEALED_ROLES:
        mode = stat.S_IMODE(os.stat(out / "heldout" / f"{role}.jsonl").st_mode)
        assert mode == 0o444


def test_development_loader_refuses_sealed_roles(built, tiny_records):
    out, _ = built
    assert load_dev(out, "train") == tiny_records["train"]
    for role in SEALED_ROLES:
        with pytest.raises(HeldoutAccessError):
            load_dev(out, role)
    with pytest.raises(ValueError):
        load_dev(out, "nonsense")


def test_heldout_requires_switch_and_token_and_is_logged(copy_of_built, built, tiny_records, monkeypatch):
    d, (_, m) = copy_of_built, built
    monkeypatch.delenv(access.ENV_VAR, raising=False)
    with pytest.raises(HeldoutAccessError):
        open_heldout(d, "test_primary", TOKEN, "unit test")
    monkeypatch.setenv(access.ENV_VAR, TOKEN)
    for bad in [("", "x"), (TOKEN, ""), ("wrong", "x")]:
        with pytest.raises(HeldoutAccessError):
            open_heldout(d, "test_primary", *bad)
    assert not (d / access.LOG_NAME).exists()  # failed attempts read nothing and log nothing
    recs = open_heldout(d, "test_primary", TOKEN, "unit test")
    assert recs == tiny_records["test_primary"]
    assert hash_heldout(d, "test_adaptive", TOKEN, "unit test") == m["files"]["heldout/test_adaptive.jsonl"]["sha256"]
    lines = (d / access.LOG_NAME).read_text().splitlines()
    assert len(lines) == 2
    ts, role, digest, purpose = lines[0].split("\t")
    assert role == "test_primary" and digest == m["files"]["heldout/test_primary.jsonl"]["sha256"] and purpose == "unit test"
    with pytest.raises(ValueError):
        open_heldout(d, "train", TOKEN, "x")


def test_only_the_access_layer_may_reference_the_sealed_directory():
    root = Path(__file__).resolve().parents[1] / "ragshield"
    # M5 amendment 0.3: the final runner (and its preflight, which only checks for the *absence* of the access log and
    # reads manifest metadata) mention the sealed paths; only final_eval._sealed_load may call the access functions
    # (enforced by tests/test_m5_runner.py::test_sealed_access_module_referenced_only_inside_sealed_load).
    allowed = {"dataset/access.py", "dataset/manifest.py", "dataset/__init__.py", "m5/final_eval.py", "m5/preflight.py"}
    offenders = []
    for f in root.rglob("*.py"):
        rel = f.relative_to(root).as_posix()
        if rel not in allowed and re.search(r"heldout|sealed_path|open_heldout", f.read_text(encoding="utf-8"), re.I):
            offenders.append(rel)
    assert offenders == []
