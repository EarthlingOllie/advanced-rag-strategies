# Eval gate: owner checklist

Manual steps for the repository owner to switch on the `eval-gate` check (`.github/workflows/eval-gate.yml`). None of them can be done from a PR. Work through them in order; the rules the gate enforces are in `CONTEXT.md` and `docs/adr/`.

## 1. Secrets

Settings → Secrets and variables → Actions → Repository secrets:

- [ ] `ANTHROPIC_API_KEY`: an Anthropic API key for the quality stage (the `3 · Full eval suite` job; generation and judge models, pinned in `rag/models.py`). Without it the quality stage exits with an error and the gate fails. The retrieval stage does not use it.
- [ ] `EVAL_GATE_PAT`: the token from step 2. Only the `ratchet-baseline` job sees it, and that job runs none of the PR's code: it checks out the PR head afresh, copies in the baseline the `full-suite` job handed over as an artifact, refuses if anything but `evals/baseline.json` changed, and pushes with git hooks off and the token in an HTTP header. If the secret is missing, a run that ratchets the baseline fails `eval-gate`.
- [ ] Set a spend limit or usage alert on the Anthropic key's workspace. Every push to a PR that touches an eval-relevant path is a paid quality-stage run.

`GITHUB_TOKEN` needs no set-up: the jobs request `contents: read`, `packages: read` and `actions: read` themselves. If Settings → Actions → General → Workflow permissions is set to restrict the default token, these explicit job permissions still apply.

Settings → Actions → General → Actions permissions: if you restrict which actions may run, allow `actions/checkout`, `actions/cache`, `actions/upload-artifact`, `actions/download-artifact`, `astral-sh/setup-uv`, `docker/login-action`, `docker/setup-buildx-action` and `docker/build-push-action`. The workflows pin each one to a full commit SHA (the tag is in a comment); bump them deliberately, for example with Dependabot's `github-actions` ecosystem.

### Fork and Dependabot PRs

- **Forks** get no secrets, so an eval-relevant fork PR fails the quality stage with an error that says so. To land one, push its commits to a branch in this repo (`git fetch <fork> <branch> && git push origin FETCH_HEAD:refs/heads/<name>`) and open the PR from that branch, after reading the code: the gate runs it with the secrets. Fork runs never push a baseline.
- **Dependabot** PRs read Dependabot secrets, not Actions secrets. A bump of `uv.lock` or `pyproject.toml` is eval-relevant, so either add `ANTHROPIC_API_KEY` and `EVAL_GATE_PAT` under Settings → Secrets and variables → Dependabot, or recreate the bump on a branch of your own as for forks.

## 2. Fine-grained PAT for the baseline commit

A push made with `GITHUB_TOKEN` does not trigger workflows, so the gate would stay pending on the bot's commit (ADR-0001). Hence a PAT:

- [ ] Settings (your account) → Developer settings → Fine-grained tokens → Generate new token.
- [ ] Resource owner: the account that owns this repo. Repository access: **Only select repositories** → this repo only.
- [ ] Repository permissions: **Contents: Read and write**. Nothing else (Metadata: read-only is added automatically). In particular not **Workflows**: without it the token cannot push a change to `.github/workflows/`, even if the job were tricked into trying.
- [ ] The account that owns the token needs write access to this repo (as the owner, you have it). Its pushes show up as yours in the PR timeline; the commit author is the bot below.
- [ ] Set an expiry and a calendar reminder to rotate it; when it expires, ratcheting PRs fail at the commit step until the secret is replaced.
- [ ] Store it as the `EVAL_GATE_PAT` repository secret.

The bot commits as `eval-gate-bot <eval-gate-bot@users.noreply.github.com>` (the `BOT_*` env in the workflow), unsigned. The gate on a commit with that author and committer and a single parent reuses its parent's result only when the commit changes nothing but `evals/baseline.json`, the parent's result passed, and the committed baseline matches the parent's recorded digest exactly. The parent's result counts only if it is an artifact of an `eval-gate.yml` `pull_request` run of the same branch in this repo. A bot commit never leads to another bot commit: if its run cannot reuse the parent's result, it runs the evals and does not push.

Anyone can claim the bot's email in a commit, so the identity is a filter, not proof; the digest match is what makes reuse safe.

## 3. Models image on GHCR

`.github/workflows/models-image.yml` publishes `ghcr.io/<owner>/advanced-rag-strategies-models` from `main` only, tagged with the `models/` tree hash (`git rev-parse HEAD:models`) and `latest`, and records the pushed digest in a `models-image-<tree hash>` artifact. The gate trusts only a record from a models-image run on `main` and pulls the image by that digest, never by tag. A PR that changes `models/` builds the image locally instead. A monthly scheduled run re-uploads the record before it expires (90 days).

- [ ] Once `models-image.yml` is on `main`, publish the current `models/` tree: Actions → models-image → Run workflow (on `main`). Later changes to `models/` on `main` publish automatically. A dispatch on any other branch only builds.
- [ ] If the scheduled refresh ever fails ("No record ... from main"), or the gate says "No models-image record from main", run the workflow on `main` again. That rebuilds the image, and an unpinned rebuild can pull newer dependencies, so check the next gate run's scores.
- [ ] Settings → Actions → General: the maximum artifact retention must be at least 90 days (the default), or the refresh interval is too long.
- [ ] Give the eval gate read access to the package, either way:
  - make it public: your profile → Packages → `advanced-rag-strategies-models` → Package settings → Change visibility → Public; or
  - keep it private and grant this repo access: Package settings → Manage Actions access → Add repository → this repo, role **Read**. (A package pushed by this repo's workflow is usually linked to it already; check that the repo is listed.)
- [ ] Check: the "Get the models image" step of a gate run's `2 · Evidence hit` job succeeds. If it fails with "Could not pull", the repo cannot read the package.
- [ ] For `docker compose up` locally, `latest` follows `main`. To match CI exactly, pull the tree tag instead: `docker pull ghcr.io/<owner>/advanced-rag-strategies-models:$(git rev-parse HEAD:models)`.

## 4. Branch ruleset on `main`

The workflow runs three stages, each gating the next: **1 · Unit tests** (`unit-tests`: pytest and the dataset precheck, no secrets), **2 · Evidence hit** (`evidence-hit`: the should-run and reuse checks, then the retrieval stage; no API key) and **3 · Full eval suite** (`full-suite`: the quality stage, the only job with `ANTHROPIC_API_KEY`). A final `eval-gate` job always runs and passes only if every stage passed or was legitimately skipped (no eval-relevant change, or a reused parent result).

The required check must be named `eval-gate` (that final job's name). Do not require the stage checks (`1 · Unit tests` and so on): `eval-gate` already covers them, and `3 · Full eval suite` is skipped on PRs that need no evals. It only appears in the picker after the workflow has run at least once, so do this after the first gate run (step 5).

- [ ] Settings → Rules → Rulesets → New branch ruleset. Target: the default branch (`main`). Enforcement: Active.
- [ ] Enable **Require status checks to pass**, add `eval-gate` (source: GitHub Actions), and tick **Require branches to be up to date before merging**. Being up to date is what makes every PR judged against the latest baseline.
- [ ] Also add `ratchet-baseline` as a required check. Otherwise a PR whose baseline push failed (an expired PAT, the branch moved) still shows a green `eval-gate` and merges without its ratcheted baseline. The job reports as skipped (which counts as passing) when there is nothing to push.
- [ ] Enable **Require a pull request before merging**, so nothing reaches `main` without the gate. The gate is defined by the PR it gates (a PR runs its own copy of `eval-gate.yml` and `evals/gate*.py`), so changes to it deserve a second reader:
  - [ ] `.github/CODEOWNERS` names the owners of `.github/`, `evals/gate.py`, `evals/gate_cli.py`, `evals/baseline.json` and `models/`. Tick **Require review from Code Owners** once there is a second person with write access (GitHub does not let you approve your own PR; until then the rule only blocks you).
  - [ ] Set **Required approvals** to at least 1 under the same condition.
  - [ ] Optionally, an organization-level ruleset can **Require workflows to pass**, which runs `eval-gate.yml` from a pinned ref instead of the PR's copy. It is not available on a personal account's repo.
- [ ] Leave the bypass list empty, or limit it to yourself for emergencies only. Do not add the PAT's account to the bypass list for this ruleset: the bot only pushes to PR branches, never to `main`.
- [ ] **Require signed commits**: the bot's commit is unsigned. If you enable it on `main`, merge PRs with **Squash and merge** only (GitHub signs the squash commit); a merge or rebase would bring the unsigned bot commit onto `main` and be rejected. Do not enable it on PR branches.
- [ ] Do not enable the **merge queue**. The gate ratchets the baseline on the PR branch, which a queue cannot do; an eval-relevant change in a `merge_group` run fails with an error that says so.
- [ ] Restrict who can run workflows by hand: only people with write access can dispatch `models-image`, and it publishes only from `main`.

PRs that change no eval-relevant path still get a passing `eval-gate` (unit tests run; evidence hit reports a pass without running evals, and the full suite is skipped), so the required check never blocks a docs-only PR. Changing a PR's base branch re-runs the gate; editing its title or body does not (that run's jobs are named `... (not run)`, e.g. `eval-gate (not run)`, so they never stand in for the real checks).

Pushes to `main` run the `index-cache` job, which builds the vector indexes and saves them to the Actions cache under `main`, so a new PR starts with warm indexes.

## 5. First baseline run

There is no committed `evals/baseline.json` yet. While `main` has none, every gate run is a bootstrap: both stages run, every sample and metric sets its own baseline (even a miss), the gate passes unless the run itself errors or the judge fails to score a sample, and the bot commits the first baseline to the PR branch. The rule that rejects a PR changing both `evals/data/` and retrieval code does not apply on bootstrap, because there is no baseline for a code regression to hide in. So the PR that introduces the gate can carry its dataset and retrieval-code changes together; no separate dataset PR is needed.

- [ ] Do steps 1 to 3 first.
- [ ] Open (or push to) the PR. The run shows a "bootstrap run" notice.
- [ ] Wait for the three stages and `eval-gate` to pass and the `ratchet-baseline` job to push `Ratchet eval baseline`. The run on that commit should report "reusing the passing result of <parent sha>" and pass in a minute or two.
- [ ] Review the baseline in the PR diff before merging: every sample has an evidence hit, quality means look plausible, both model IDs are recorded. A new sample that misses its evidence sets a baseline of its own miss; fix such samples before merging rather than lock them in.
- [ ] Download the `eval-gate-logs-retrieval-<sha>` and `eval-gate-logs-quality-<sha>` artifacts if you want to inspect individual samples (`uv run inspect view` on the unzipped logs).
- [ ] Then add the ruleset (step 4).

To re-baseline later, the rules in `CONTEXT.md` apply: a changed dataset re-baselines its quality metrics, a changed model ID re-baselines all quality metrics. Never edit `evals/baseline.json` by hand (the gate compares against the base's baseline, and fails with `baseline_edited` when a commit not authored by the bot changed it), and never delete it: once `main` has a baseline, a PR without one fails the gate (`baseline_missing`) instead of bootstrapping again.

## 6. Dataset review

The gate is only as good as its datasets. These samples were drafted for the gate and need an owner's read before the first baseline locks them in. For each, check the question is answerable from the handbook, the target is correct, and every evidence quote is the minimal text that supports it (`uv run python evals/validation.py` already checks that quotes are exact corpus substrings and that multi samples span two sections).

Hand-written (`evals/data/handbook_qa.jsonl`):

- [ ] `multi-part-time-floor-allowance`
- [ ] `multi-senior-overtime`
- [ ] `multi-firmware-freeze`
- [ ] `trap-friday-deploy`: the evidence must contradict the false premise, not merely mention the topic.

Generated (`evals/data/generated_qa.jsonl`), whose backfilled evidence is thin (too little quoted text to carry the target):

- [ ] `gen-02`
- [ ] `gen-09`
- [ ] `gen-16`

For each, add or widen evidence quotes so they cover the whole target, or remove the sample. Ideally do this in the bootstrap PR, before its baseline merges. After `main` has a baseline, dataset changes need a dataset-only PR (no retrieval-code changes): a changed dataset re-baselines that dataset's quality metrics, and a sample whose evidence changes is treated as new.
