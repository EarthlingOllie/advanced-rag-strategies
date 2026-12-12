# Eval gate: owner checklist

Manual steps for the repository owner to switch on the `eval-gate` check (`.github/workflows/eval-gate.yml`). None of them can be done from a PR. Work through them in order; the rules the gate enforces are in `CONTEXT.md` and `docs/adr/`.

## 1. Secrets

Settings → Secrets and variables → Actions → Repository secrets:

- [ ] `ANTHROPIC_API_KEY`: an Anthropic API key for the quality stage (generation and judge models, pinned in `rag/models.py`). Without it the quality stage exits with an error and the gate fails. The retrieval stage does not use it.
- [ ] `EVAL_GATE_PAT`: the token from step 2. The workflow uses it only to push the ratcheted-baseline commit. If it is missing, a run that ratchets the baseline fails at the commit step.

`GITHUB_TOKEN` needs no set-up: the job requests `contents: read`, `packages: read` and `actions: read` itself. If Settings → Actions → General → Workflow permissions is set to restrict the default token, these explicit job permissions still apply.

## 2. Fine-grained PAT for the baseline commit

A push made with `GITHUB_TOKEN` does not trigger workflows, so the gate would stay pending on the bot's commit (ADR-0001). Hence a PAT:

- [ ] Settings (your account) → Developer settings → Fine-grained tokens → Generate new token.
- [ ] Resource owner: the account that owns this repo. Repository access: **Only select repositories** → this repo only.
- [ ] Repository permissions: **Contents: Read and write**. Nothing else (Metadata: read-only is added automatically).
- [ ] Set an expiry and a calendar reminder to rotate it; when it expires, ratcheting PRs fail at the commit step until the secret is replaced.
- [ ] Store it as the `EVAL_GATE_PAT` repository secret.

The bot commits as `eval-gate-bot <eval-gate-bot@users.noreply.github.com>` (the `BOT_*` env in the workflow). The gate on a commit with that author reuses its parent's result only when the commit changes nothing but `evals/baseline.json`, the parent's result passed, and the committed baseline matches the parent's recorded digest exactly.

## 3. Models image on GHCR

The gate pulls `ghcr.io/<owner>/advanced-rag-strategies-models:<git rev-parse HEAD:models>`, published by `.github/workflows/models-image.yml`. A PR that changes `models/` builds the image locally instead.

- [ ] Once `models-image.yml` is on `main`, publish the current `models/` tree: Actions → models-image → Run workflow (on `main`). Later changes to `models/` on `main` publish automatically.
- [ ] Give the eval gate read access to the package, either way:
  - make it public: your profile → Packages → `advanced-rag-strategies-models` → Package settings → Change visibility → Public; or
  - keep it private and grant this repo access: Package settings → Manage Actions access → Add repository → this repo, role **Read**. (A package pushed by this repo's workflow is usually linked to it already; check that the repo is listed.)
- [ ] Check: a gate run's "Pull the models image" step succeeds. If it fails with "Could not pull", the tag for the current `models/` tree has not been published or the repo cannot read the package.

## 4. Branch ruleset on `main`

The required check must be named `eval-gate` (the job name). It only appears in the picker after the workflow has run at least once, so do this after the first gate run (step 5).

- [ ] Settings → Rules → Rulesets → New branch ruleset. Target: the default branch (`main`). Enforcement: Active.
- [ ] Enable **Require status checks to pass**, add `eval-gate` (source: GitHub Actions), and tick **Require branches to be up to date before merging**. Being up to date is what makes every PR judged against the latest baseline.
- [ ] Enable **Require a pull request before merging**, so nothing reaches `main` without the gate.
- [ ] Leave the bypass list empty, or limit it to yourself for emergencies only. Do not add the PAT's account to the bypass list for this ruleset: the bot only pushes to PR branches, never to `main`.

PRs that change no eval-relevant path still get a passing `eval-gate` (the job reports a pass without running evals), so the required check never blocks a docs-only PR.

## 5. First baseline run

There is no committed `evals/baseline.json` yet. While `main` has none, every gate run is a bootstrap: both stages run, every sample and metric sets its own baseline (even a miss), the gate passes unless the run itself errors or the judge fails to score a sample, and the bot commits the first baseline to the PR branch. The rule that rejects a PR changing both `evals/data/` and retrieval code does not apply on bootstrap, because there is no baseline for a code regression to hide in. So the PR that introduces the gate can carry its dataset and retrieval-code changes together; no separate dataset PR is needed.

- [ ] Do steps 1 to 3 first.
- [ ] Open (or push to) the PR. The run shows a "bootstrap run" notice.
- [ ] Wait for the run to pass and push `Ratchet eval baseline`. The run on that commit should report "reusing the passing result of <parent sha>" and pass in a minute or two.
- [ ] Review the baseline in the PR diff before merging: every sample has an evidence hit, quality means look plausible, both model IDs are recorded. A new sample that misses its evidence sets a baseline of its own miss; fix such samples before merging rather than lock them in.
- [ ] Download the `eval-gate-logs-<sha>` artifact if you want to inspect individual samples (`uv run inspect view` on the unzipped logs).
- [ ] Then add the ruleset (step 4).

To re-baseline later, the rules in `CONTEXT.md` apply: a changed dataset re-baselines its quality metrics, a changed model ID re-baselines all quality metrics. Never edit `evals/baseline.json` by hand, and never delete it: once `main` has a baseline, a PR without one fails the gate (`baseline_missing`) instead of bootstrapping again.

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
