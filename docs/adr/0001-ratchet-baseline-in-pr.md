# The eval gate ratchets the baseline inside the PR, via a bot commit

The eval gate compares the gated strategy against a baseline committed to the repo. When a run passes and beats the baseline, CI ratchets it by pushing a baseline-only commit to the PR branch with a fine-grained PAT. The baseline change is then visible in review and lands with the change that earned it. On that bot commit, the gate does not re-run the evals. It verifies that the head commit changes only the baseline file and that its parent passed with exactly those scores, and reuses that result. "Require branches up to date before merge" is on, so concurrent PRs re-run against the latest baseline.

## Considered Options

- **Ratchet on `main` after merge**: simpler, but the baseline change is never reviewed, and pushing to a protected `main` needs a bypass.
- **Author commits the proposed baseline by hand**: re-runs the full eval, doubling judge cost per PR.
- **Push with `GITHUB_TOKEN`**: does not trigger workflows, so the head commit would have no required check and merge would block.

## Consequences

- The ratchet is asymmetric. Evidence hit takes new per-sample scores. A quality metric moves only when it beats its baseline by more than the tolerance. Otherwise passing PRs could ratchet the baseline down by the tolerance each time, or a lucky judge run could raise the bar.
- A PR may not change both `evals/data/` and `rag/`, because a dataset change triggers a re-baseline that could hide a code regression. Changing the generation or judge model is also a re-baseline event.
