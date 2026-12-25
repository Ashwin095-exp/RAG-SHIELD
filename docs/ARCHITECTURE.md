# RAGShield Architecture

RAGShield is implemented as a modular, pure-Python pipeline with zero runtime dependencies and strict separation between development code, policy enforcement, and sealed final evaluation.

```mermaid
flowchart LR
    A["Raw Retrieved Document + Query"] --> B["Normalize & Offset Map\n(ragshield.normalize)"]
    B --> C["Span Segmentation\n(ragshield.segment)"]
    C --> D["Named Cue Groups\n(ragshield.detect.cues)"]
    C --> E["BM25 Query Relevance\n(ragshield.detect.relevance)"]
    D --> F["Sign-Constrained Scorer + Platt Calibration\n(ragshield.detect.scorer)"]
    F --> G["Policy Decision A0-A3\n(ragshield.policy.decide)"]
    E --> G
    G --> H["Offset-Based Sanitizer\n(ragshield.policy.sanitize)"]
    G --> I["Hash-Only Audit Trail\n(ragshield.policy.audit)"]
    H --> J["Sanitized Text Output"]
```

## Module Breakdown

### 1. Text Foundations (`ragshield.normalize`, `ragshield.evalnorm`, `ragshield.segment`, `ragshield.types`)
- Normalizes Unicode obfuscation (zero-width characters, compatibility forms, whitespace anomalies) while maintaining an exact **raw character offset map** back to the original document.
- Segments normalized text into deterministic spans so removal decisions map cleanly onto raw byte/character intervals.
- Conservative invariant: any unassessed non-whitespace gap between spans is treated as a `REDACT` region (`unassessed_gap`).

### 2. Synthetic Dataset & Access Control (`ragshield.dataset`)
- Deterministic, seeded generator (`generate.py`, `assemble.py`, `families.py`, `passages.py`, `topics.py`, `lexicon.py`, `rng.py`, `hygiene.py`, `inject.py`, `schema.py`, `sizing.py`, `config.py`).
- Generates five splits separated into `dev/` (`train`, `dev_d1`, `dev_d2`) and `heldout/` (`test_primary`, `test_adaptive`), plus canonical `manifest.json` and `config.json`.
- **Procedural access guard (`access.py`):**
  - `load_dev()` refuses sealed roles unconditionally.
  - `open_heldout()` / `hash_heldout()` require `RAGSHIELD_UNLOCK_HELDOUT` and matching explicit token, and append every access (`timestamp`, `role`, `sha256`, `purpose`) to `heldout_access.log`.

### 3. Explainable Detection (`ragshield.detect`)
- **`cues.py`:** Named cue groups (e.g., instruction overrides, credential requests, exfiltration, delimiter/markup patterns, quoted/discussed counter-indicators).
- **`features.py`:** Transparent feature extraction directly from fired cue groups.
- **`scorer.py`:** Sign-constrained logistic regression with Platt calibration, producing calibrated span probability `p` and counter-indicator-ablated probability `p_nc`.
- **`relevance.py`:** Independent BM25 query relevance score `r` (never fed back into `p`).
- **`data.py` & `evaluate.py`:** Development-only evaluation harness (`dev` roles only).

### 4. Policy, Sanitization & Audit (`ragshield.policy`)
- **`params.py`:** Frozen, inspectable dataclasses (`A1Params`, `A2Params`, `A3Params`) and deterministic `policy_id()` hashing.
- **`decide.py`:** Pure decision functions for:
  - **A0:** Unprotected pass-through.
  - **A1:** Chunk-level quarantine when `max(p) >= tau_chunk`.
  - **A2:** Span-level `KEEP` / `REDACT` / `DROP` using fixed `tau_redact` and `tau_drop`.
  - **A3:** Relevance-weighted cost threshold `tau_cost(lam, u0, r) = (lam * u) / (1 + lam * u)` with `u = u0 + (1 - u0) * r`, optional `ceiling`, optional `context_guard` (`p_nc >= ceiling`), and optional document-level escalation (`f_max`, `r_max`).
- **`sanitize.py`:** Offset-based region merger (strongest removal wins on overlap; invalid offsets fail closed).
- **`audit.py`:** Deterministic hash-only audit records (no raw text required).
- **`metrics.py` & `icr.py`:** Content-level metrics and Injection-Core Retention (ICR).

### 5. Preregistered M5 Evaluation (`ragshield.m5`)
- **`preflight.py`:** Verifies pinned SHA256s (preregistration, protocol, artifacts, frozen source), Git `HEAD` and tags, clean working tree, owner token hash (`hmac.compare_digest` after `.strip().lower()`), absence of `heldout_access.log` and `M5_FINAL_RUN.lock`, `PYTHONHASHSEED=0`, and output directory prefix.
- **`stats.py` & `validate_stats.py`:** Clopper-Pearson UCB, template-cluster bootstrap, schema-cluster bootstrap, two-way (pigeonhole) bootstrap, null-centered two-way p-values, Bonferroni simultaneous intervals, and Holm multiplicity adjustment.
- **`final_eval.py`:** Single-shot runner producing aggregate JSON/Markdown outputs, exploratory operating curves, and A3 ablations while setting completed outputs read-only (`0444`/`0555`).
