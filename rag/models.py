"""Pinned model IDs for evals.

The single place generation and judge models are named. The eval gate records these IDs in
the baseline, and a change to either re-baselines the quality metrics.
"""

GENERATION_MODEL = 'anthropic/claude-sonnet-5-5'
JUDGE_MODEL = 'anthropic/claude-sonnet-5-5'
GENERATION_TEMPERATURE = 0.0
JUDGE_TEMPERATURE = 0.0

# Transport errors (rate limits, timeouts) are retried with backoff before a result reaches the
# gate. Every other error is not retried, so the judge's real failures still fail the gate.
TRANSPORT_RETRIES = 3
