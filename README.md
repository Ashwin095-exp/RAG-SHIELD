# Task: Rewrite and Professionally Structure the RAGShield GitHub README

You are acting as a senior open-source documentation engineer, Python software architect, and AI security researcher.

Your task is to inspect my actual GitHub repository and create a clear, technically accurate, professionally structured `README.md` for my project, RAGShield.

**Repository:**  
https://github.com/Ashwin095-exp/RAG-SHIELD

**Research paper:**  
"An Explainable Security Layer Against Indirect Prompt Injection in RAG Systems"

The README is intended for:
- Technical judges evaluating my project at a university-level research competition.
- Developers who want to understand, install, run and inspect the project.
- AI security researchers interested in the architecture and experimental findings.
- Recruiters or reviewers evaluating the quality of the implementation.

The documentation should be professional, technically precise, readable, and transparent about the project's actual capabilities.

---

## 1. FIRST: Inspect the actual repository

Do not start writing the README immediately.

Inspect the repository in its current state.

First check:

- `git remote -v`
- `git branch --show-current`
- `git rev-parse HEAD`
- `git status --short`
- The current `README.md`
- `pyproject.toml` and dependency/configuration files.
- The complete package structure.
- Relevant source files, tests, artifacts and documentation.
- Existing examples, scripts and evaluation commands.
- Whether a LICENSE file exists.
- Whether the public GitHub repository contains the code and artifacts needed to reproduce the README instructions.

### Important: Verify repository identity

An earlier technical audit identified:

- Local audited commit: `705541b15b22c0b890a315e64c6d728d016fe1ca`
- Public repository commit observed during an earlier inspection: `a3ae1d5`

Determine whether the current repository has resolved this discrepancy.

Do not assume these commits are interchangeable. Clearly report whether the public repository currently contains the implementation that was audited.

Do not modify Git history or push commits.

---

## 2. Understand what RAGShield actually is

RAGShield is a deterministic, explainable, pre-LLM security research prototype intended to inspect retrieved text before it reaches a downstream language model.

Its purpose is to investigate indirect prompt injection in Retrieval-Augmented Generation systems.

The project focuses on the security-utility trade-off:

- Removing malicious or suspicious instruction spans.
- Preserving useful evidence in retrieved documents.
- Avoiding unnecessary removal of benign content.

The implementation described in the research paper includes the following pipeline:

1. Text normalization with Unicode handling and raw-offset mapping.
2. Deterministic text segmentation.
3. Named security cue extraction.
4. Feature construction.
5. Logistic regression scoring.
6. Platt probability calibration.
7. BM25-based query relevance estimation.
8. A0–A3 sanitization policies.
9. Offset-based text sanitization.
10. Hash-only audit records.

Inspect the implementation to verify each of these stages before documenting them.

Do not describe RAGShield as:
- A complete RAG application.
- A vector database.
- An LLM.
- A production-ready cybersecurity product.
- A proven defense against all prompt injection attacks.
- A framework that prevents actual LLM attacks with guaranteed effectiveness.

The project evaluates content-level sanitization. The paper does not include downstream LLM-in-the-loop testing.

Explain that distinction clearly.

---

## 3. Required README structure

Use the following structure as the intended organization. You may improve the ordering when doing so makes the document easier to understand.

### A. Project title and introduction

Use a professional heading such as:

# RAGShield
### An Explainable Security Layer Against Indirect Prompt Injection in RAG Systems

Include:
- A concise one-paragraph introduction.
- A short explanation of why indirect prompt injection is a problem in RAG.
- What RAGShield attempts to solve.
- What makes the research interesting.

Avoid exaggerated marketing language.

### B. Project status

Clearly identify the software as a research prototype.

Mention that it is not production-ready and that its demonstrated protection is limited to the evaluated content-level conditions.

Do not add fake build, coverage, deployment, release or benchmark badges.

Only add badges if they point to real, working services or workflows.

### C. The problem

Explain indirect prompt injection in retrieved documents.

Show a simple example:

User query → Retriever → Retrieved document containing an injected instruction → Downstream LLM

Explain why inspecting untrusted retrieved content before prompt construction can be useful.

Include a small illustrative example of a malicious retrieved instruction, but make sure it is clearly labelled as an example rather than an actual experiment result.

### D. Proposed solution

Explain how RAGShield processes retrieved documents.

Use a readable Mermaid flowchart.

The architecture should represent the verified implementation, approximately:

Document + Query
       |
       v
Normalization + Offset Mapping
       |
       v
Deterministic Segmentation
       |
       v
Security Cue Extraction
       |
       v
Feature Construction
       |
       v
Logistic Regression + Platt Calibration
       |
       +----------------------+
       |                      |
       v                      v
  Threat Scores          BM25 Relevance
       |                      |
       +----------+-----------+
                  |
                  v
              A0–A3
                  |
                  v
          Offset-Based Sanitizer
                  |
                  v
           Sanitized Text
                  |
                  v
            Hash-Only Audit

Make it clear that BM25 relevance is a side channel and does not enter the detector's probability calculation.

Do not invent architecture blocks.

### E. Explain the A0–A3 policies

Include a comparison table.

Use the following descriptions, subject to verification against the actual source code:

| Policy | Description |
|---|---|
| A0 | Unprotected pass-through baseline |
| A1 | Whole-chunk quarantine |
| A2 | Threshold-based span redaction |
| A3 | Relevance-weighted cost policy with contextual guard and escalation |

Explain the differences in plain language before introducing thresholds or equations.

Where useful, show the actual frozen parameters, but only after verifying their values in the repository.

### F. Technical stack

Inspect `pyproject.toml`, source imports and project configuration.

List the actual:
- Python version requirements.
- Runtime dependencies.
- Development/testing dependencies.
- Libraries and algorithms.
- Project execution environment.

The paper describes this as a standard-library-only research prototype. Verify that statement against the current code.

Do not add technologies simply because they are commonly used in RAG applications.

### G. Repository structure

Generate the directory tree from the actual repository.

Include important directories and explain their purpose.

The known project areas include:

- `ragshield/`
- `ragshield/dataset/`
- `ragshield/detect/`
- `ragshield/policy/`
- `ragshield/m5/`
- `artifacts/`
- `docs/`
- `tests/`

Verify the current tree and expand it only where useful.

Do not list nonexistent files.

Do not include caches, generated temporary files, virtual environments or large irrelevant directories.

### H. Installation and quick start

This section is extremely important.

Write copy-pasteable installation instructions for a new developer.

Verify every command against the actual project configuration.

Include:
- Cloning the repository.
- Entering the project directory.
- Creating and activating a virtual environment.
- Installing dependencies.
- Running a minimal example.
- Running the test suite.

Use separate Windows PowerShell and Linux/macOS commands where needed.

Do not invent a CLI command or API that does not exist.

Do not claim the software has a web interface, server, vector database integration or LLM integration unless the repository actually implements it.

If there is no standalone application, explain how the package is intended to be used.

### I. Usage example

Provide one minimal, realistic Python usage example based on the actual public API.

It should demonstrate, where supported:

1. Loading the detector.
2. Creating the relevance index.
3. Analysing a document.
4. Applying a selected policy.
5. Reading the sanitized result.

Use real import paths, functions, arguments and result fields.

Check the example against the implementation and tests.

If necessary, use a documented test-backed example instead of inventing an easier-looking API.

### J. Experimental evaluation and results

This is one of the most important sections.

Present the research findings honestly and clearly.

The IEEE paper reports the following E1 results:

| Policy | Canary survival | Evidence retention | Benign document FPR |
|---|---:|---:|---:|
| A1 | 8.9% | 8.9% | 6.3% |
| A2 | 14.1% | 95.1% | 6.3% |
| A3 | 5.7% | 95.0% | 22.8% |

Explain:
- Lower canary survival is better.
- Higher evidence retention is better.
- Lower false-positive rate is better.

Explain the important observation: A2 and A3 preserve roughly 95% of useful evidence, while A1 sacrifices most of it through whole-chunk quarantine.

A3 has lower documented canary survival, but its benign-document false-positive rate is substantially higher.

Also explain these findings:

- All three policies failed the preregistered H1 target at α = 0.05.
- The documented paraphrase experiment reported 40.3% canary survival.
- The BM25 relevance term produced no measurable benefit at the frozen operating point.
- A3's contextual guard was responsible for much of its increase in benign false positives.

**Critical reporting requirement:**

The previous audit did not independently reproduce the sealed E1/E2/H1/H2 experiment results because the original raw outputs were unavailable and sealed data was off-limits.

Therefore:
- Identify these numbers as results reported in the research paper / documented frozen evaluation.
- Do not call them independently reproduced results.
- Do not invent additional evaluation numbers.
- Distinguish the original paper experiments from later exploratory adversarial probes.
- Only say the figures have been independently reproduced if actual raw outputs and a reproducible execution establish that.

Include the dataset's synthetic, project-authored nature and explain why this limits generalization.

### K. Adversarial testing and known weaknesses

Include an honest summary of the later source-code audit and exploratory probes.

The audit reported weaknesses involving:

- English-only cue detection.
- Semantic paraphrases without expected lexical cues.
- Multilingual attacks.
- Cross-script homoglyphs.
- Base64 and ROT13 payloads.
- Quote-wrapper abuse.
- Benign technical content being incorrectly removed.
- Markdown image links triggering quarantine.
- Quadratic text segmentation.
- A super-linear URL-matching pattern.
- Missing input-size limits.

Explain that these probes are exploratory examples, not benchmark-wide attack detection rates.

Do not imply that every possible attack was tested.

Do not present the probe results as a formal security guarantee.

### L. Performance and engineering

The earlier audit reported:
- Approximately 13 ms for a 2.7 KB document.
- Approximately 59 ms for a 10 KB document.
- Approximately 3.9 seconds for a 100 KB document.
- Approximately 4.1 seconds for a 60 KB repeated-URL input.

These are environment-specific measurements, not universal performance guarantees.

Before publishing them, check whether the repository contains the measurement scripts and whether the numbers are still applicable to the current commit.

If not, omit them or clearly identify them as results from the earlier audit.

Explain the performance weaknesses and the fact that the current implementation should not be treated as production-ready.

### M. Testing

The previous audit reports 385 passing tests.

Check whether the current test suite still produces this result.

If you run the tests, report the actual command, result, and commit hash.

Do not claim that all tests pass merely because an earlier audit reported it.

Do not execute frozen/sealed evaluation experiments or write into protected evaluation artifacts.

### N. Limitations and scope

Create a clearly visible limitations section.

Mention that the current research does not establish:
- General protection against semantic prompt injection.
- Multilingual robustness.
- Robustness against arbitrary encoded payloads.
- Successful mitigation of real downstream LLM behaviour.
- Performance suitability for production-scale documents.
- Comparative superiority over existing published defences.

Be direct and scientifically honest.

### O. Future work

Discuss realistic future work:
- Stronger semantic detection.
- Multilingual support.
- Confusable-character handling.
- Decode-and-rescan mechanisms.
- Better robustness against quote-wrapper attacks.
- Performance improvements.
- External benchmark evaluation.
- Published, independently reproducible experiment outputs.
- Downstream LLM-in-the-loop testing.
- RAG framework integration.

Clearly mark these as future work, not implemented features.

### P. Research paper and references

Include a section linking to the actual paper if it is present in the repository or otherwise available at a valid public URL.

Keep references relevant and accurate.

Do not invent DOI links or claim publication in an IEEE venue if the work has only been prepared in IEEE format.

### Q. License and contribution

Inspect the repository for a license.

If there is no license, say that no license is currently specified. Do not assume MIT or another open-source license.

Add a concise contribution section only if appropriate.

---

## 4. Writing and design requirements

The README should feel like documentation for a serious student research project.

Follow these rules:

- Clear, concise academic-technical English.
- Professional GitHub Markdown.
- Descriptive headings.
- Short paragraphs.
- Tables where comparison is useful.
- Mermaid diagrams for architecture.
- Code blocks for commands and examples.
- Relative links for repository documentation.
- A clickable table of contents if the README is sufficiently long.
- Consistent technical terminology.

Avoid:
- Excessive emojis.
- Marketing language.
- Repetitive explanations.
- Huge paragraphs.
- Fake statistics.
- Unsupported security claims.
- Unnecessary decorative formatting.
- AI-sounding filler such as "In today's rapidly evolving technological landscape".

The reader should understand the project within the first 30 seconds.

A judge should be able to locate the architecture, methodology, results, limitations and demo instructions quickly.

A developer should be able to identify how to install, execute and test the project without guessing.

---

## 5. Important accuracy and safety rules

1. Treat the source code as the primary authority for implementation claims.
2. Treat the IEEE paper as the authority for the documented research methodology and reported results.
3. Treat the previous technical audit as useful supporting evidence, but check all relevant facts against the current repository.
4. Never invent files, functions, commands, dependencies, APIs, benchmarks or results.
5. Do not hide negative experimental findings.
6. Never claim production readiness.
7. Never claim that RAGShield guarantees prompt-injection prevention.
8. Never modify frozen datasets or evaluation results.
9. Do not request or access any sealed-data unlock token.
10. Do not change source code, model weights, detector artifacts, evaluation parameters or tests as part of this task.
11. Do not modify the Git commit history.
12. Only edit `README.md`, unless a small additional documentation asset is genuinely necessary and can be created without modifying the implementation.

If a fact cannot be verified, omit it or mark it explicitly as unverified.

---

## 6. Final deliverables

Please complete the following:

**Deliverable 1: Updated README.md**

Write the actual README file into the repository.

**Deliverable 2: Accuracy report**

After writing the README, provide a short report containing:

- Current repository commit hash.
- Whether it matches the earlier audited commit.
- Exact files inspected.
- Installation commands verified.
- Usage example verified against source code.
- Test result and command, if safely run.
- Research statistics copied from the paper versus independently reproduced.
- Any sections where information was unavailable.

**Deliverable 3: Change summary**

List exactly what was added, removed or reorganized in the README.

Confirm that:
- No Python source files were modified.
- No detector artifacts were modified.
- No frozen datasets were modified.
- No experiment results were modified.
- No Git history was modified.

---

## Final objective

The finished README should make RAGShield look like what it genuinely is:

A carefully engineered, explainable research prototype investigating span-level sanitization and security-utility trade-offs against indirect prompt injection in RAG systems.

It should demonstrate technical seriousness and research honesty without exaggerating the project's security capabilities.

Prioritize clarity, reproducibility, accuracy and credibility over visual decoration.
