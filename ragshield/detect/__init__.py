"""M3: explainable injection detection (cues -> features -> logistic scorer -> calibration) and query relevance.

No LLM, network, GPU or UI dependency.  Detection never reads the query: relevance lives in
``relevance`` and cannot change an injection probability.
"""
