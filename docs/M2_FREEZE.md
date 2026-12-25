# M2 freeze record

| item | value |
|---|---|
| dataset version | `ragshield-ds-0.1.1` |
| manifest status | `FROZEN` |
| generator code commit | `cf3a9df6edc72976ef1287d536a6057b60ad2615` |
| generator combined sha256 (manifest) | `fbfb6ce90976f7056d7cf2ac15ab1be2f85ec62606e2897da8d20449cce14904` |
| config sha256 | `82eb34c53c28be07d2231fac34e89cdac1fbbf88e7846983f23830a46c492b4a` |
| master_seed / lexicon_seed | `20261220` / `20261220` |
| **manifest_sha256** (self-hash, field excluded) | `6ff4451714673bab8202e985bf8378419e33072c9575a0f0b1ecdf6a7ad99d1e` |
| sha256 of manifest.json file bytes | `c9e7158ed290781c315b602b2f22dcfd749ac8f41438f73c4de569a5b740aa4b` |
| sha256 of config.json file bytes | `34ef5d29efa891678c34c563da178df83487c9032570a150fb67f1f52758334d` |
| dataset location (outside the repo) | `/home/claude/ragshield_datasets/ragshield-ds-0.1.1/` |
| git tag | `m2-dataset-frozen-v0.1.1` |

Records per file (sha256): train 6600 `cfca348e…8de0`; dev_d1 2600 `b1b09bb1…b467`; dev_d2 2600 `d474997a…4916`;
test_primary 4200 `422177aa…a4ed` (sealed); test_adaptive 1800 `5b39bb6e…0134` (sealed).
Full per-file hashes are in the manifest.

Approved decisions (2026-12-20): C-only primary confirmatory population; CB separate secondary; adaptive a separate
generalization experiment; counts unchanged; 37 added templates and goal-balanced attacks kept; dev/train similarity limitation
retained (manifest `known_limitations`); no claim of statistical independence or of Clopper-Pearson conservatism under heterogeneity.

Reproduce: `python -m ragshield.dataset.manifest --out NEWDIR` at commit `cf3a9df` must give an identical `manifest.json`.
Held-out files were never opened or read during the freeze; determinism of sealed data is shown by the in-process hashes in the manifest.
Any change to sizes, seeds, families or sampling requires a new `dataset_version`.
