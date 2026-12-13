# ADR-0003: Per-metric quality tolerance

Status: accepted (amends issue #1's flat 0.05 tolerance)

## Context

Issue #1 set one tolerance for every quality metric: a dataset mean may fall 0.05 below its baseline before the gate fails. That tolerance is meant to absorb judge noise, not real regressions.

`factual_correctness` is noisier than that. Two identical real runs (same code, data and pinned models, no judge failures) gave a `handbook_qa` `factual_correctness` mean of 0.579, then one 0.074 lower. Its standard error is about 0.07. With a flat 0.05 the gate would fail an unchanged PR on noise alone, and would ratchet the baseline up on a lucky run that honest PRs then cannot meet.

## Decision

- Tolerances are per metric, in one named mapping in `evals/gate.py`: `TOLERANCES = {'factual_correctness': 0.10}`, with `DEFAULT_TOLERANCE = 0.05` for every other quality metric (`context_recall`, `context_precision`, `faithfulness`).
- The same per-metric tolerance applies both ways: to failing on a drop and to ratcheting on a gain.
- Each failing metric in the gate output names the tolerance it was judged against.
- Evidence hit is unchanged: deterministic, no tolerance.

## Consequences

- An unchanged PR no longer fails on `factual_correctness` judge noise of the size seen so far.
- A real `factual_correctness` regression of up to 0.10 can pass the gate. The ratchet still stops repeated small drops from compounding, since the baseline never moves down.
- A metric whose run-to-run noise exceeds its tolerance should get its own entry in `TOLERANCES`, backed by evidence from repeated identical runs and recorded here or in a new ADR. Don't raise `DEFAULT_TOLERANCE` to fix one noisy metric.
