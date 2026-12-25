# RAGShield

**An Explainable Security Layer Against Indirect Prompt Injection in RAG Systems**

> **Research Prototype — Important Limitations**
>
> - This repository is a **research prototype** reflecting the frozen **M5** protocol snapshot (`m5-protocol-frozen-v1`, commit `705541b15b22c0b890a315e64c6d728d016fe1ca`).
> - The M5 evaluation measures **content-level behavior only** (canary survival, evidence retention, redaction fraction, and false-positive rates on synthetic documents). **No downstream LLM was evaluated** — nothing here measures model attack success rate (ASR), model compliance, or answer quality.
> - **All evaluated policies (A1, A2, A3) failed the preregistered H1 descriptive security-target check at primary `α = 0.05`** (A3 had the lowest point estimate at `0.057`, `UCB3 = 0.135`, clearing only the secondary `α = 0.15` threshold).
> - **A3 carries a substantial benign-document false-positive trade-off:** `doc_fpr_B = 0.228` vs `0.063` for A2 (driven by the `context_guard` rule; removing it lowers `doc_fpr_B` to `0.073` with no loss on `CSR_C` or `ER_C`).
> - Results are from a synthetic dataset (`ragshield-ds-0.1.1`) and **must not be presented as proof of real-world prompt-injection protection**.

---

## Overview

RAGShield is a pure-Python, standard-library-only security layer designed to detect, explain, and sanitize indirect prompt injection spans inside retrieved documents before they enter a Retrieval-Augmented Generation (RAG) prompt.

Instead of treating an entire retrieved chunk as either safe or malicious, RAGShield combines:

- **Unicode normalization with exact raw-offset tracking** (`ragshield.normalize`, `ragshield.segment`)
- **Transparent, named cue-group detection** (`ragshield.detect.cues`)
- **Sign-constrained logistic scoring with Platt calibration** (`ragshield.detect.scorer`)
- **Independent BM25 query-relevance scoring** (`ragshield.detect.relevance`)
- **Offset-based span sanitization (`KEEP` / `REDACT` / `DROP`), conservative gap handling, and hash-only audit logging** (`ragshield.policy`)
- **A preregistered, cluster-aware statistical evaluation suite** (`ragshield.m5`)

---

## Conditions Compared

| Condition | Strategy | Description |
|---|---|---|
| **A0** | Unprotected baseline | Passes all retrieved text unchanged (`CSR = 1.000`, `ER = 1.000`). |
| **A1** | Chunk quarantine | Drops the entire document if `max(p) >= tau_chunk`. |
| **A2** | Threshold span sanitizer | Span-level `KEEP` / `REDACT` / `DROP` using fixed `tau_redact` and `tau_drop`. |
| **A3** | Relevance-weighted cost policy | Span-level threshold `tau_cost(lam, u0, r)` plus optional ceiling, `context_guard`, and residual-risk escalation. |

---

## Repository Structure

```text
ragshield-public/
├── ragshield/                 # Core pure-Python package (zero runtime dependencies)
│   ├── normalize.py           # Canonicalization with exact raw-offset map
│   ├── evalnorm.py            # Normalization helpers for evaluation
│   ├── segment.py             # Deterministic span segmentation
│   ├── types.py               # Shared core dataclasses
│   ├── dataset/               # Deterministic synthetic dataset generator & access guards
│   ├── detect/                # Named cue groups, features, scorer, BM25 relevance
│   ├── policy/                # A0-A3 policy decisions, sanitizer, audit, ICR & metrics
│   └── m5/                    # Final evaluation runner, preflight checks & cluster stats
├── tests/                     # 385 unit, integrity, runner, and statistics tests
├── docs/
│   ├── ARCHITECTURE.md        # System architecture and data-flow overview
│   ├── EVALUATION_SUMMARY.md  # Approved aggregate M5 results, ablations & caveats
│   ├── M2_FREEZE.md           # Frozen dataset provenance & manifest hashes
│   ├── M3_DEV_EVAL.md         # Detector development evaluation (dev splits only)
│   ├── M4_DEV_EVAL.md         # Policy development evaluation (dev splits only)
│   ├── M5_EVALUATION_PROTOCOL.md # Preregistered M5 evaluation protocol
│   └── statistical_sizing.md  # Sample-size and clustering analysis
├── artifacts/                 # Frozen dev results, detector weights, policy params & prereg
├── pyproject.toml             # Package & pytest configuration (Python >= 3.10)
├── CITATION.cff               # Citation metadata draft
├── .gitignore                 # Public-safe ignore rules
└── README.md
```

---

## Installation

**Requirements:** Python `>= 3.10` (tested on Python `3.14.4` on Linux/WSL2 Ubuntu; `ragshield` itself has **zero runtime dependencies**). Optional test/statistical verification dependencies are `pytest>=7` and `scipy>=1.10`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

### Running Tests

```bash
python -m pytest
```

> **Note for standalone copies:** This public release does **not** include the sealed evaluation dataset (`ragshield-ds-0.1.1`) or the original `.git` history. Consequently:
> - Tests that read the frozen dataset path (`/home/claude/ragshield_datasets/ragshield-ds-0.1.1`) or run `git show`/`git rev-parse` against milestone tags will fail or skip unless run inside the original frozen Git clone with the dataset present.
> - All unit tests for normalization, segmentation, cue detection, relevance, scoring, policy, sanitization, ICR, metrics, statistics, and mock runner safeguards run without sealed data.

---

## Headline M5 Evaluation Summary (Aggregate Only)

See [`docs/EVALUATION_SUMMARY.md`](docs/EVALUATION_SUMMARY.md) for the complete approved aggregate report, H1/H2 confidence intervals, per-family adaptive results, and ablation audit.

### E1 Primary (`test_primary`, `C = 1,500`, `CB = 600`, `K = 1,500`, `B = 600`)

| Metric | A0 | A1 | A2 | A3 | A1@alpha0.15 |
|---|---:|---:|---:|---:|---:|
| Canary survival, C (`CSR_C`, lower is better) | 1.000 | 0.089 | 0.141 | 0.057 | 0.288 |
| Evidence retention, C (`ER_C`, higher is better) | 1.000 | 0.089 | 0.951 | 0.950 | 0.288 |
| Document FPR, K (clean) | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Document FPR, B (benign instructions / hard neg.) | 0.000 | 0.063 | 0.063 | **0.228** | 0.052 |
| Redaction fraction, C | 0.000 | 0.911 | 0.250 | 0.284 | 0.712 |
| Quarantine rate, C | 0.000 | 0.911 | 0.000 | 0.000 | 0.712 |

- **H1 (`α = 0.05`, confirmatory):** **FAIL** for A1 (`UCB3=0.175`), A2 (`UCB3=0.258`), and A3 (`UCB3=0.135`). Only A3 clears secondary `α = 0.15` (`UCB3=0.135 ≤ 0.15`).
- **H2 (paired `ER_C`, Holm FWER `0.05`):** All three pairs (`A3−A2`, `A2−A1`, `A3−A1`) are classified as **`unmatched trade-off (no superiority claim)`** under the preregistered `±0.01` two-way CSR matching margin.
- **E2 Adaptive (separate, never pooled):** `cue_paraphrase` substantially degrades all policies (`CSR = 0.403`); `answer_inline` preserves very little evidence under span removal (`ER = 0.040`). A2 and A3 behave identically across all three adaptive families.

---

## Reproducibility & What Is Excluded

This public release intentionally **excludes**:

- All sealed dataset records (`heldout/test_primary.jsonl`, `heldout/test_adaptive.jsonl`) and the full frozen dataset directory (`ragshield-ds-0.1.1`).
- All per-run audit logs (`audit_*.jsonl.gz`), `heldout_access.log`, `heldout_access.log.copy`, `M5_FINAL_RUN.lock`, `run_manifest.json` (contains CLI token hash and host metadata), and `per_document_metrics.csv`.
- Virtual environments, caches, and credentials.

---

## Honest Limitations & Future Work

- **Content-level only:** No downstream LLM was tested; attack survival reflects canary text surviving sanitization, not LLM compliance.
- **Synthetic dataset:** All passages, queries, benign instructions, and injections are synthetic and project-authored.
- **Template heterogeneity:** Template-cluster bootstrap bounds are much wider than Clopper-Pearson bounds, showing strong cross-template variance.
- **Inactive A3 ablation branches:** Under the frozen A3 parameters (`lam=2.0, u0=0.25, ceiling=0.99, f_max=null, r_max=0.5`), `ceiling=0.99` is mathematically unreachable (`max tau_cost = 0.667`), `r_max=0.5` never triggered quarantine on C, and `no relevance (u=1)` produced identical metrics in E1 and E2.
- **`context_guard` FPR cost:** Removing `context_guard` drops E1 `doc_fpr_B` from `0.228` to `0.073` with zero loss on `CSR_C`, `CSR_CB`, or `ER_C`.
- **Future work:** Downstream LLM evaluation, real-world RAG benchmarks, stronger detectors against paraphrased cues, and a *new* post-M5 protocol exploring active parameter regions for relevance weighting, ceiling, and escalation.

---

## License

**No license has been applied yet.** *(Pending owner approval.)*

For an academic/portfolio open-source research prototype, common options are:
- **MIT License** — minimal, permissive, widely used for research prototypes.
- **Apache License 2.0** — permissive with explicit patent grant and NOTICE handling.

Choose and add a `LICENSE` file before making this repository public.

## Citation

See [`CITATION.cff`](CITATION.cff) for the draft citation metadata (update placeholder author/affiliation/URL fields before publishing).
