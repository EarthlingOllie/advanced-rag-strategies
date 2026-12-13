# ADR-0005: Bootstrap the baseline when the base has none

Status: accepted (covers a case issue #1 doesn't)

## Context

The eval gate compares each PR against the baseline committed on its base (`evals/baseline.json`). Issue #1 assumes that baseline exists. It doesn't say what happens when it doesn't, which is the case for the PR that introduces the gate, and for any base before the first baseline merges.

Without a rule, the gate would have nothing to compare against and would either error or pass with no evidence. The first baseline also has to come from somewhere, and ADR-0001 already rules out the author writing it.

## Decision

When the PR's base has no `evals/baseline.json`, the gate run is a bootstrap:

- Both stages run. Every sample and metric sets its own baseline, even a sample that misses. Judge failures still fail the gate (ADR-0002).
- The gate passes, and the bot commits the first baseline to the PR branch, as for any ratchet (ADR-0001).
- The rule that rejects a PR changing both the eval datasets and retrieval code is skipped. That rule stops a code regression hiding inside a re-baseline; with no baseline there is nothing to compare against and nothing to hide in. This follows the same reasoning as US25.

The baseline is never committed by hand, on bootstrap or after. Any commit that changes `evals/baseline.json` and is not authored by the bot fails the gate with `baseline_edited`.

Once `main` has a baseline, a PR that deletes it fails the gate with `baseline_missing` rather than bootstrapping again.

## Consequences

- The PR that introduces the gate can carry its datasets and retrieval code together, and gets its first baseline without a separate dataset PR.
- The first baseline is whatever the bootstrap run produced, misses included. It shows up in the PR diff and should be reviewed there before merge (see `docs/eval-gate-owner-checklist.md`).
- Whether a run is a bootstrap is decided by the base commit only, never the PR branch, so a PR can't opt into bootstrap by deleting the baseline.
- Don't relax `baseline_missing` to allow re-bootstrapping once `main` has a baseline: that would let any PR reset the ratchet.
