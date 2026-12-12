# RAG Evaluation

How retrieval strategies over the handbook corpus are measured, and how changes are held to a quality bar before merge.

## Language

### Samples

**Sample**:
One question with its reference answer, used to evaluate a strategy.
_Avoid_: Test case, example, row

**Sample kind**:
The category a sample tests: single, multi, trap or negative.
_Avoid_: Type, category

**Single**:
A sample answerable from one passage of the corpus.

**Multi**:
A sample whose answer needs passages from more than one place in the corpus.
_Avoid_: Multi-hop question

**Trap**:
A sample whose question carries a false premise, which the corpus contradicts.
_Avoid_: Trick question

**Negative**:
A sample the corpus does not answer. The correct response is to say so.
_Avoid_: Unanswerable, out-of-scope

**Evidence**:
Verbatim quotes from the corpus that a strategy must retrieve to answer a sample.
_Avoid_: Gold passage, reference context

### Measurement

**Evidence hit**:
The share of a sample's evidence that appears in the chunks retrieved for it.
_Avoid_: Retrieval recall, hit rate

**Quality metrics**:
The judge-scored measures of retrieval and answer quality: context recall, context precision, faithfulness and factual correctness.
_Avoid_: RAGAS scores, LLM metrics

**Gated strategy**:
The one strategy whose scores block merge. Currently `hybrid`.
_Avoid_: Production strategy, default strategy

### Gate

**Eval gate**:
The required merge check. It passes only if the retrieval stage passes and then the quality stage passes.
_Avoid_: Eval CI, quality check

**Retrieval stage**:
The first stage of the eval gate. It scores evidence hit on retrieval alone, with no generation.

**Quality stage**:
The second stage of the eval gate. It scores the quality metrics and runs only after the retrieval stage passes.

**Baseline**:
The recorded scores the eval gate compares against, kept in the repository.
_Avoid_: Benchmark, threshold

**Tolerance**:
How far a quality metric may fall below its baseline and still pass.
_Avoid_: Margin, slack

**Regression**:
For evidence hit, a sample whose score falls below its baseline. For a quality metric, a dataset mean that falls more than the tolerance below its baseline.

**Ratchet**:
Raising the baseline after a passing run. Evidence hit takes the new per-sample scores. A quality metric moves only when it beats its baseline by more than the tolerance. The baseline never moves down except on a re-baseline.
_Avoid_: Baseline bump

**Re-baseline**:
Resetting quality-metric baselines because a dataset changed, which makes old means incomparable.
