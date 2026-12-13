# ADR-0004: No temperature pinning

Status: accepted (amends issue #1's US28)

## Context

Issue #1 (US28) asked for generation and the judge to run at a pinned low temperature, so that repeated runs of the same code give the same scores.

The pinned model, `claude-sonnet-5-5`, rejects any non-default `temperature`, `top_p` or `top_k` with a 400. That applies to generation and to the judge. ragas also sends `temperature=0.01` and `top_p=0.1` by default on its litellm provider, so judge calls failed even when our own code set nothing.

## Decision

- No sampling parameters are sent. Generation passes no temperature to Inspect's `GenerateConfig`, and `rag/models.py` defines no temperature constants.
- The judge client (`_judge_completion` in `evals/scorers.py`) strips `temperature`, `top_p` and `top_k` from every call before routing it, which removes ragas's defaults.
- Determinism comes from the pinned model IDs in `rag/models.py` plus the per-metric tolerances in `evals/gate.py` (ADR-0003), not from temperature 0.

Implemented in commit 7693c3f.

## Consequences

- Judge calls no longer fail with a 400, so they don't show up as `grader_failed` and fail the gate (ADR-0002).
- Run-to-run judge noise is the accepted consequence. The tolerances exist to absorb it; ADR-0003 records how large it is and how the tolerances were sized.
- If a later pinned model accepts a low temperature again, pinning it could reduce noise and allow tighter tolerances. Revisit this ADR and ADR-0003 together.
- Don't add sampling parameters back (in our code or through a ragas upgrade) without checking that the pinned models accept them.
