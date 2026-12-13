# ADR-0002: Any judge failure fails the eval gate

Status: accepted

## Context

The quality stage scores each sample with LLM-judged RAGAS metrics. A judge call can fail: an exception, output the scorer can't parse, or a NaN score. The scorer then records the sample as unscored (`reason` `grader_failed` or `scoring_failed`), and a dataset mean is computed over the samples that were scored.

If unscored samples were just dropped from the mean, the samples the judge found hardest, often the ones a change broke, could silently leave the comparison, and a regression would pass the gate.

Some samples are unscored by design: negatives have no evidence or reference contexts, so evidence hit and some quality metrics don't apply to them. Those are not failures.

## Decision

- Transport errors (rate limits, timeouts) are retried by the LiteLLM client, about 3 times with backoff, before the scorer sees a result. Flaky networking should not look like a judge failure.
- Every other judge failure surfaces as an unscored sample, and any such sample fails the gate, whatever the dataset mean.
- Samples unscored by design (negatives) are excluded from this rule and from the means.

## Consequences

- A dropped sample can never hide a regression.
- A persistent judge problem blocks merge until it is fixed or the run is retried. This is deliberate: the alternative is a gate that can pass on less data than it claims.
- The gate's failure output names each unscored sample, so the cause can be found without opening raw logs.
- Don't relax this to "fail only if more than N samples are unscored" without revisiting this ADR.
