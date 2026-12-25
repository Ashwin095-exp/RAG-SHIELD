"""M5 final-evaluation infrastructure (runner, statistics, preflight).

This package is the ONLY place that may reference the sealed-data access module, and only inside
``final_eval._sealed_load``.  Development code (``detect``, ``policy``) never does.
"""
