"""Pinned model IDs for evals.

The single place generation and judge models are named. The eval gate records these IDs in
the baseline, and a change to either re-baselines the quality metrics.
"""

GENERATION_MODEL = 'anthropic/claude-sonnet-5-5'
JUDGE_MODEL = 'anthropic/claude-sonnet-5-5'

# No sampling parameters are set. Current Claude models (including the pinned
# claude-sonnet-5-5) reject a non-default temperature/top_p/top_k with a 400, so neither
# generation nor the judge pins temperature. Run-to-run stability comes from the pinned model
# IDs above plus the gate's per-metric tolerances (evals/gate.py TOLERANCES, ADR-0003), not
# from temperature 0. See ADR-0004.

# Transport errors (rate limits, timeouts) are retried with backoff before a result reaches the
# gate. Every other error is not retried, so the judge's real failures still fail the gate.
TRANSPORT_RETRIES = 3
