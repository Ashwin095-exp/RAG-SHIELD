Act as a senior GitHub README designer, technical writer, and research-software documentation engineer.

I want you to completely redesign the README.md of my existing repository:

Repository: https://github.com/Ashwin095-exp/RAG-SHIELD

Project: RAGShield — An Explainable Security Layer Against Indirect Prompt Injection in RAG Systems.

## PRIMARY OBJECTIVE

Create an exceptionally polished, visually impressive, professional, and engaging GitHub README that communicates both the research contribution and the software engineering behind RAGShield.

Use the visual quality and presentation style of excellent open-source cybersecurity and AI research repositories.

Do not create a generic README template.

## 1. VISUAL IDENTITY

Create a consistent RAGShield identity:

- Dark navy / black background aesthetic.
- Electric cyan, violet and subtle green accents.
- Cybersecurity and AI research visual language.
- Custom RAGShield shield logo.
- Large, visually impressive hero banner.
- Animated SVG elements where appropriate.
- Professional badges.
- Clean typography and spacing.
- Carefully designed section separators.

Create original SVG assets inside:

`docs/assets/`

Required assets:
- `ragshield-banner.svg`
- `ragshield-logo.svg`
- `ragshield-architecture.svg`
- `policy-comparison.svg`
- `ragshield-results.svg`
- `indirect-injection.svg`
- `sanitization-example.svg`

The hero banner should include subtle animation, such as moving network connections or scanning effects.

Use GitHub-compatible SVG and Markdown. Do not rely on JavaScript, unsupported HTML, or external services that might break rendering.

## 2. PROJECT INTRODUCTION

Present RAGShield as a research-driven software project addressing indirect prompt injection in Retrieval-Augmented Generation systems.

Explain:
- What RAG is.
- What indirect prompt injection means.
- Why retrieved documents cannot automatically be trusted.
- Why whole-document removal can destroy useful evidence.
- How RAGShield explores explainable, span-level security decisions.

Make the introduction engaging without making unsupported security claims.

## 3. RESEARCH CONTRIBUTION

Document the actual research design:

- Unicode NFKC normalization.
- Raw-offset mapping.
- Deterministic span segmentation.
- Named security cue extraction.
- Explainable logistic-regression scoring.
- Platt calibration.
- Independent BM25 relevance scoring.
- Policy-based sanitization.
- Hash-only audit records.

Explain the relationship between these components.

## 4. ARCHITECTURE

Create an original architecture diagram illustrating:

Retrieved document + query
→ Unicode normalization
→ Offset mapping
→ Span segmentation
→ Cue extraction
→ Feature construction
→ Explainable scoring
→ Policy engine
→ Sanitized output + audit.

Show that BM25 relevance is an independent policy signal and does not alter detector probability.

## 5. POLICY COMPARISON

Explain the four experimental policies:

- A0: Unprotected pass-through.
- A1: Whole-chunk quarantine.
- A2: Fixed-threshold span-level sanitization.
- A3: Adaptive cost-sensitive policy.

Create a visually appealing comparison diagram.

Explain their security and evidence-retention trade-offs.

## 6. EXPERIMENTAL RESULTS

Read the actual evaluation artifacts and documentation in the repository.

Use the documented M5 E1 primary evaluation figures:

| Policy | Canary survival | Evidence retention | Benign document FPR |
| A1 | 8.9% | 8.9% | 6.3% |
| A2 | 14.1% | 95.1% | 6.3% |
| A3 | 5.7% | 95.0% | 22.8% |

Create a custom research-results visualization.

Explain what the numbers mean rather than simply displaying them.

IMPORTANT:
- Explicitly disclose that all A1–A3 conditions failed the preregistered H1 criterion at α = 0.05.
- Explain A3's higher false-positive rate.
- Do not hide negative findings.
- Do not fabricate performance improvements.
- Do not imply successful downstream LLM attack prevention.
- Clearly distinguish content-level experimental metrics from actual attack success.

## 7. SOFTWARE DOCUMENTATION

Include:

- Technology stack.
- Repository structure.
- Installation.
- Virtual environment setup for Windows and Linux.
- Package installation.
- Usage examples verified against the actual source code.
- Test execution.
- Architecture documentation links.
- Evaluation documentation links.

Do not invent APIs, commands, test counts, publication details or capabilities.

## 8. RESEARCH PRESENTATION

Include a dedicated research section containing:

- Research motivation.
- Research objectives.
- Experimental methodology.
- Evaluation metrics.
- Results.
- Limitations.
- Future research directions.
- Citation information.

Use the actual research title:

"An Explainable Security Layer Against Indirect Prompt Injection in RAG Systems."

Do not invent a DOI, conference acceptance, journal publication or paper URL.

## 9. README STRUCTURE

Use a polished structure:

1. Hero banner and project identity.
2. Badges.
3. Project overview.
4. Problem statement.
5. Research objectives.
6. Key features.
7. System architecture.
8. How it works.
9. Security policy comparison.
10. Technology stack.
11. Repository structure.
12. Experimental methodology.
13. Research results.
14. Adversarial findings.
15. Installation.
16. Usage.
17. Limitations.
18. Future work.
19. Research and citation.
20. Contributing.
21. Author.

## 10. IMPLEMENTATION REQUIREMENTS

You have permission to modify README.md and create the required visual assets.

Before implementing:
- Inspect the repository.
- Read its existing documentation.
- Verify the source-code APIs.
- Inspect the actual M5 evaluation summary and artifacts.
- Reuse accurate technical information.

During implementation:
- Preserve existing source code and research artifacts.
- Do not modify frozen experimental results or protocol files.
- Do not delete existing documentation.
- Keep all image references relative and GitHub-compatible.
- Ensure all SVG files are valid.
- Avoid unnecessary external dependencies.

After implementation:
- Verify all README image paths.
- Check Markdown structure and links.
- Render or preview the README if tooling permits.
- Check that no unsupported claims or fabricated results were introduced.
- Provide a concise implementation report listing changed files and verification results.

## FINAL QUALITY BAR

The result should look like a serious, professionally maintained AI-security research project.

It should communicate three things immediately:

1. This is a technically substantial software implementation.
2. This is a research project with a defined experimental methodology.
3. The authors understand both the strengths and limitations of their findings.

Make the README visually memorable, technically accurate, and engaging enough that a researcher, recruiter, or open-source developer would want to explore the repository.
