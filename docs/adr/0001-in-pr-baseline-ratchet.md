# ADR-0001: Ratchet the baseline inside the PR, via a bot commit that reuses its parent's result

Status: accepted

## Context

The eval gate compares each PR against a committed **baseline**. When a PR improves results, the baseline should **ratchet** up so the improvement is protected from then on. Something has to write the new baseline, and it has to land somewhere.

Options considered:

1. **Update the baseline on `main` after merge.** A post-merge job commits the new baseline. The baseline change is never reviewed, it lands in a commit separate from the change that earned it, and a PR merged before that job finishes is judged against a stale baseline.
2. **Ask the author to commit the baseline.** Easy to forget, easy to hand-edit, and the gate would have to trust a file the author wrote.
3. **CI commits the ratcheted baseline to the PR branch** (chosen).

## Decision

On a pass, CI computes the ratcheted baseline. If it differs from the committed one, CI pushes a commit to the PR branch that changes only `evals/baseline.json`, using a fine-grained PAT (this repo only, contents: write). A PAT is needed because a push made with `GITHUB_TOKEN` does not trigger workflows, which would leave the required check pending on the new head.

The eval gate on that bot commit does not re-run the evals. It reuses its parent's result, but only when all of these hold:

- the head commit is authored by the bot;
- the commit changes only the baseline file;
- the parent commit's `eval-gate` result passed;
- the committed baseline is exactly the ratcheted baseline the parent's run produced (CI records its hash with the parent's result).

Otherwise the gate runs normally.

## Consequences

- The baseline change is in the PR diff, so it is reviewed and merges with the change that earned it. New samples that miss are visible there too.
- Because branches must be up to date with `main`, every PR is judged against the latest baseline, and two PRs can't both ratchet from the same stale one.
- The ratchet costs no extra eval run, and can't loop: the bot commit takes the reuse path, which never produces another baseline commit.
- The reuse path is a way to skip evals, so its conditions are strict. Don't loosen them (for example, reusing on any baseline-only commit regardless of author or parent) without revisiting this ADR.
- Don't "fix" the bot commit by moving the ratchet to a post-merge job: see option 1.
- Fork PRs can't use the PAT; they are out of scope for this solo repo.
