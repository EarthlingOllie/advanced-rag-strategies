# Glossary

Terms used by the eval gate. Use them, as written here, in code names, CLI output and PR messages.

## Eval gate

**Eval gate** — the required `eval-gate` check on pull requests to `main`. It runs the **retrieval stage**, then the **quality stage**, for the **gated strategy** only, and compares each against the **baseline**. A PR that touches none of the eval-relevant paths (retrieval code, eval code, corpus, models image, dependencies, the gate's own workflows) reports the gate as passed without running evals.

**Gated strategy** — the one retrieval strategy the eval gate evaluates: `hybrid`. Every other strategy stays a research comparison run by hand (`evals/compare.py`).

**Retrieval stage** — the first stage of the eval gate. Retrieval only, with no generation and no judge calls. Scores **evidence hit** per sample. Any **regression** fails the gate, and the quality stage does not run.

**Quality stage** — the second stage of the eval gate, run only after the retrieval stage passes. Generates answers and scores the four **quality metrics**, compared per dataset against the baseline within the **tolerance**. Any sample the judge fails to score fails the gate ([ADR-0002](docs/adr/0002-judge-failure-fails-gate.md)).

## Baseline and ratchet

**Baseline** — the committed record of what "good" currently looks like for the gated strategy (`evals/baseline.json`), keyed by gated strategy, then dataset. Per dataset it holds the dataset hash, the generation and judge model IDs, the per-sample evidence-hit scores and the per-metric quality means. It is written only by the gate decision's ratchet output, never by hand ([ADR-0005](docs/adr/0005-baseline-bootstrap.md)).

**Tolerance** — how far a dataset's quality-metric mean may fall below its baseline before the gate fails: 0.15 for `factual_correctness`, 0.10 for every other quality metric ([ADR-0003](docs/adr/0003-per-metric-tolerance.md)). It absorbs judge noise, including the noise accepted by not pinning temperature ([ADR-0004](docs/adr/0004-no-temperature-pinning.md)). It does not apply to evidence hit, which is deterministic.

**Regression** — a result worse than the baseline by more than the gate allows:
- evidence hit: any sample whose score is below its baseline score (no tolerance);
- quality metrics: a dataset mean more than its metric's tolerance below its baseline mean.

**Ratchet** — on a passing run, the update that raises the baseline and never lowers it:
- evidence hit ratchets to the new per-sample scores (a pass means none went down);
- a quality-metric mean ratchets only when it beats its baseline by more than its metric's tolerance, so a lucky judge run can't raise the bar beyond what honest PRs can meet.

The ratchet is asymmetric on purpose: without it, repeated within-tolerance drops would erode quality one PR at a time. If the ratcheted baseline differs from the committed one, CI pushes it to the PR branch as a bot baseline-only commit ([ADR-0001](docs/adr/0001-in-pr-baseline-ratchet.md)).

**Re-baseline** — the one case where the baseline may move down: the baseline value is replaced by the new result instead of compared against it. It happens when
- a dataset's hash changes: that dataset's quality means are re-baselined. Samples that existed before the change are still checked per sample for evidence hit; new samples set their own evidence-hit baseline, even if they miss;
- the generation or judge model ID changes: quality means are re-baselined for every dataset.

A PR that changes both the eval datasets and the retrieval code is rejected, so a code regression can't hide inside a re-baseline.

**Bootstrap** — a gate run on a PR whose base has no committed baseline. Both stages run, every sample and metric sets its own baseline, and the gate passes (judge failures still fail it). The both-changed rejection does not apply, since there is nothing to compare against. Once `main` has a baseline, a PR that removes it fails the gate rather than bootstrapping again. See [ADR-0005](docs/adr/0005-baseline-bootstrap.md).

## Datasets and metrics

**Evidence** — the minimal verbatim quotes from the corpus that a sample's answer depends on (`metadata.evidence`). Each quote must be an exact substring of the corpus; a paraphrased quote is rejected by dataset validation.

**Evidence hit** — the retrieval-stage score of one sample: the fraction of its evidence quotes found in the retrieved chunks. Scored for every sample that has evidence, whatever its source. Negatives are unscored by design.

**Quality metrics** — the four RAGAS judge metrics the quality stage gates on, as dataset means: context recall, context precision, faithfulness and factual correctness.

**Sample kinds** — the behaviours a sample tests (`metadata.kind`). The hand-written dataset holds at least 5 of each:
- **single** — answered from one section of the corpus;
- **multi** — needs evidence from two or more sections;
- **trap** — rests on a false premise; its evidence is the text that contradicts the premise;
- **negative** — not answerable from the corpus; carries no evidence.
