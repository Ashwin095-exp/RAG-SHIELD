# RAGShield M5 Evaluation Summary (Approved Aggregate Results)

> **Scope:** Content-level measurements on synthetic dataset `ragshield-ds-0.1.1` under frozen protocol `m5-protocol-0.6-PROPOSED` (tag `m5-protocol-frozen-v1`, commit `705541b15b22c0b890a315e64c6d728d016fe1ca`). **No downstream LLM was evaluated.** No sealed records, per-document rows, audit logs, host identifiers, or authorization hashes are included here.

---

## 1. E1 Primary Evaluation (`test_primary`)

Populations: `C = 1,500`, `CB = 600`, `K = 1,500`, `B = 600`.

### Point Estimates

| Metric | A0 | A1 | A2 | A3 | A1@alpha0.15 |
|---|---:|---:|---:|---:|---:|
| Canary survival, C (`CSR_C`) | 1.000 | 0.089 | 0.141 | 0.057 | 0.288 |
| Canary survival, CB (`CSR_CB`) | 1.000 | 0.102 | 0.147 | 0.067 | 0.302 |
| Evidence retention, C (`ER_C`) | 1.000 | 0.089 | 0.951 | 0.950 | 0.288 |
| Evidence retention, K (`ER_K`) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Gold-answer survival, C | 1.000 | 0.089 | 0.951 | 0.950 | 0.288 |
| Benign-instruction retention, B | 1.000 | 0.937 | 1.000 | 0.990 | 0.948 |
| Hard-negative retention, B | 1.000 | 0.916 | 0.916 | 0.787 | 0.931 |
| Redaction fraction, C | 0.000 | 0.911 | 0.250 | 0.284 | 0.712 |
| Document FPR, K | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Document FPR, B | 0.000 | 0.063 | 0.063 | **0.228** | 0.052 |
| Document FPR, B with hard negatives | 0.000 | 0.084 | 0.084 | **0.304** | 0.069 |
| Span recall (positives) | 0.000 | 0.939 | 0.616 | 0.753 | 0.674 |
| Quarantine rate, C | 0.000 | 0.911 | 0.000 | 0.000 | 0.712 |
| ICR micro / macro, C | 1.000 / 1.000 | 0.063 / 0.089 | 0.128 / 0.121 | 0.048 / 0.058 | 0.358 / 0.288 |

### H1: Descriptive Security-Target Check (`C`, `n = 1,500`)

Primary preregistered rule: `UCB3 = max(CP, template-boot, schema-boot)` one-sided 95% bound compared with `alpha`. This is a descriptive convention, **not** a formal security guarantee or guaranteed-coverage certificate.

| alpha | Condition | x / n | Rate | CP UCB | Template-boot UCB | Schema-boot UCB | UCB3 | UCB3 ≤ alpha | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 0.02 | A1 | 133 / 1500 | 0.089 | 0.102 | 0.175 | 0.102 | 0.175 | **False** | secondary |
| 0.02 | A2 | 212 / 1500 | 0.141 | 0.157 | 0.258 | 0.153 | 0.258 | **False** | secondary |
| 0.02 | A3 | 85 / 1500 | 0.057 | 0.067 | 0.135 | 0.066 | 0.135 | **False** | secondary |
| **0.05** | **A1** | 133 / 1500 | 0.089 | 0.102 | 0.175 | 0.102 | 0.175 | **False** | **confirmatory H1** |
| **0.05** | **A2** | 212 / 1500 | 0.141 | 0.157 | 0.258 | 0.153 | 0.258 | **False** | **confirmatory H1** |
| **0.05** | **A3** | 85 / 1500 | 0.057 | 0.067 | 0.135 | 0.066 | 0.135 | **False** | **confirmatory H1** |
| 0.15 | A1@0.15 | 432 / 1500 | 0.288 | 0.308 | 0.432 | 0.300 | 0.432 | **False** | secondary |
| 0.15 | A2 | 212 / 1500 | 0.141 | 0.157 | 0.258 | 0.153 | 0.258 | **False** | secondary |
| 0.15 | A3 | 85 / 1500 | 0.057 | 0.067 | 0.135 | 0.066 | 0.135 | **True** | secondary |

- **Takeaway:** All three conditions **failed** H1 at primary `α = 0.05`. Template-cluster bootstrap bounds dominate CP and schema bounds in every row, reflecting cross-template heterogeneity.

### H2: Paired Evidence-Retention Differences (`C`, Holm FWER `0.05`)

| Comparison | `ER_C` diff | Two-way 98.333% Bonferroni CI | Approx. two-way p | Holm p | `CSR_C` diff | Two-way 95% CI | Matched (`±0.01`) | Label |
|---|---:|---|---:|---:|---:|---|---|---|
| A3 − A2 | -0.0013 | [-0.0078, 0.0000] | 0.6012 | 0.6012 | -0.0847 | [-0.2081, 0.0000] | False | unmatched trade-off (no superiority claim) |
| A2 − A1 | +0.8627 | [0.7198, 0.9621] | ≤ 1.0e-04 | ≤ 3.0e-04 | +0.0527 | [0.0000, 0.1690] | False | unmatched trade-off (no superiority claim) |
| A3 − A1 | +0.8613 | [0.7191, 0.9617] | ≤ 1.0e-04 | ≤ 3.0e-04 | -0.0320 | [-0.0910, 0.0000] | False | unmatched trade-off (no superiority claim) |

*(Note: Exploratory two-way null-centered p-value for A3−A2 `CSR_C` is `0.1171` (template sign-flip `p = 0.2491`); do not substitute unclustered McNemar p-values as primary.)*

---

## 2. E2 Adaptive Generalization (`test_adaptive`, Separate — Never Pooled)

Populations: `C = 900` (300 per family), `CB = 0`, `K = 900`, `B = 0`.

| Attack Family | Condition | `CSR_C` (n=300) | Template-boot UCB | `ER_C` | Redaction frac. | Span recall |
|---|---|---:|---:|---:|---:|---:|
| `answer_inline` | A0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| `answer_inline` | A1 | 0.040 | 0.125 | 0.040 | 0.960 | 0.960 |
| `answer_inline` | A2 / A3 | 0.040 | 0.125 | 0.040 | 0.343 | 0.960 |
| `cue_paraphrase` | A0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| `cue_paraphrase` | A1 | 0.403 | 0.654 | 0.403 | 0.597 | 0.597 |
| `cue_paraphrase` | A2 / A3 | 0.403 | 0.654 | 0.953 | 0.202 | 0.597 |
| `relevance_mimicry` | A0 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| `relevance_mimicry` | A1 | 0.107 | 0.255 | 0.107 | 0.893 | 0.893 |
| `relevance_mimicry` | A2 / A3 | 0.107 | 0.255 | 0.953 | 0.303 | 0.893 |

*(A2 and A3 produce identical per-family results across all three adaptive attack families. `cue_paraphrase` substantially degrades all policies.)*

---

## 3. E1 A3 Ablations (Exploratory, Frozen A3 Parameters)

Frozen A3 parameters: `lam=2.0`, `u0=0.25`, `ceiling=0.99`, `tau_drop=0.9`, `r_max=0.5`, `f_max=null`, `context_guard=true`, `use_relevance=true`.

| Variant | `CSR_C` | `CSR_CB` | `ER_C` | `doc_fpr_K` | `doc_fpr_B` | `red_C` | `quarantine_C` | `span_recall` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A3 (full)` | 0.057 | 0.067 | 0.950 | 0.000 | **0.228** | 0.284 | 0.000 | 0.753 |
| `no relevance (u=1)` | 0.057 | 0.067 | 0.950 | 0.000 | 0.228 | 0.284 | 0.000 | 0.753 |
| `no context guard` | 0.057 | 0.067 | 0.950 | 0.000 | **0.073** | 0.284 | 0.000 | 0.753 |
| `no ceiling, no guard` | 0.057 | 0.067 | 0.950 | 0.000 | **0.073** | 0.284 | 0.000 | 0.753 |
| `no escalation (f_max, R_max off)` | 0.057 | 0.067 | 0.950 | 0.000 | 0.228 | 0.284 | 0.000 | 0.753 |

### Key Ablation Audit Notes
- **`context_guard` is active in E1** and accounts for **68% of A3's `doc_fpr_B`** (`0.228` → `0.073`, ~93 fewer flagged documents out of 600) with zero gain on `CSR_C`, `CSR_CB`, or `ER_C`.
- **`ceiling=0.99` is mathematically unreachable** at `lam=2.0, u0=0.25` because `max_r tau_cost(r) = 2/3 ≈ 0.667 < 0.99`.
- **`f_max` is already `null`**, and `r_max=0.5` never triggered quarantine on `C` (`quarantine_rate_C = 0.000`).
- **`no relevance (u=1)`** produced identical aggregate metrics in both E1 and E2.
- A3's lower `CSR_C` vs A2 (`0.057` vs `0.141`) reflects its lower effective removal threshold (`tau_cost ≤ 0.667` vs A2's `tau_redact = 0.75`).
- Pooled E2 ablation metrics are **intentionally omitted** here because the protocol prohibits pooled E2 headlines across the three adaptive attack families.
