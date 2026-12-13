import math
from typing import Any

from inspect_ai.scorer import Scorer, scorer, Target, Score, mean, stderr
from inspect_ai.solver import TaskState

from ragas.llms import llm_factory
from ragas.metrics.collections import ContextRecall, ContextPrecisionWithReference, FactualCorrectness, Faithfulness

from rag import ROUTER

SAMPLING_PARAMS = ('temperature', 'top_p', 'top_k')


async def _judge_completion(*args, **kwargs):
    """Route a judge call without sampling parameters.

    The pinned judge model rejects non-default temperature/top_p/top_k (see rag.models), and
    ragas sends temperature=0.01, top_p=0.1 by default on the litellm provider. They are dropped
    here; determinism comes from the pinned model ID plus the gate's per-metric tolerance
    (gate.TOLERANCES, ADR-0003).
    """
    for key in SAMPLING_PARAMS:
        kwargs.pop(key, None)
    return await ROUTER.acompletion(*args, **kwargs)


# ragas 0.4.4 defaults max_tokens to 1024, which truncates the judge's structured output
# (instructor IncompleteOutputException, scored as grader_failed); 4096 leaves headroom.
JUDGE_MAX_TOKENS = 4096

judge_llm = llm_factory('ragas-judge', provider='litellm', client=_judge_completion, max_tokens=JUDGE_MAX_TOKENS)

@scorer(metrics=[mean(), stderr()])
def evidence_hit() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:

        if state.metadata.get('kind') == 'negative':
            return Score.unscored(explanation='No evidence to retrieve, negative sample.')

        if not state.metadata.get('evidence'):
            return Score.unscored(
                reason='invalid_sample',
                explanation='Non-negative sample has no attached evidence.'
            )

        evidence_matches: int = 0
        evidence_missing: list[str] = []
        for evidence in state.metadata.get('evidence'):
            if any(evidence in chunk for chunk in state.metadata.get('chunks')):
                evidence_matches += 1
            else:
                evidence_missing.append(evidence)

        explanation = f'Found {evidence_matches}/{len(state.metadata.get('evidence'))}.'
        if evidence_missing:
            explanation += f' Missing Evidence: {', '.join(evidence_missing)}'

        return Score(value=evidence_matches / len(state.metadata.get('evidence')), explanation=explanation, metadata={})
    return score

async def _ragas_score(metric: Any, **inputs: Any) -> Score:
    try:
        result = await metric.ascore(**inputs)
    except Exception as error:
        return Score.unscored(reason='grader_failed', explanation=f'{type(error).__name__}: {error}')

    # A NaN is a judge failure (issue #1 US11, ADR-0002), even when RAGAS returns it for lack of
    # anything to judge (e.g. Faithfulness on an answer with no statements): the gate fails
    # rather than score it by guesswork, and the explanation says which case it may be.
    if result.value is None or math.isnan(result.value):
        return Score.unscored(
            reason='scoring_failed',
            explanation=(
                f'RAGAS {type(metric).__name__} returned no value (NaN). RAGAS does this when the judge '
                'output cannot be used, or when there is nothing to judge (e.g. no statements in the '
                'answer, no attributions in the reference).'
            ),
        )

    return Score(value=result.value)

@scorer(metrics=[mean(), stderr()])
def context_recall() -> Scorer:
    metric = ContextRecall(llm=judge_llm)

    async def score(state: TaskState, target: Target) -> Score:
        if state.metadata.get('kind') == 'negative':
            return Score.unscored(explanation='Nothing to score, negative sample.')

        return await _ragas_score(
            metric,
            user_input=state.input_text,
            retrieved_contexts=state.metadata.get('chunks'),
            reference=target.text
        )

    return score

@scorer(metrics=[mean(), stderr()])
def context_precision() -> Scorer:
    metric = ContextPrecisionWithReference(llm=judge_llm)

    async def score(state: TaskState, target: Target) -> Score:
        if state.metadata.get('kind') == 'negative':
            return Score.unscored(explanation='Nothing to score, negative sample.')

        return await _ragas_score(
            metric,
            user_input=state.input_text,
            retrieved_contexts=state.metadata.get('chunks'),
            reference=target.text
        )

    return score

@scorer(metrics=[mean(), stderr()])
def faithfulness() -> Scorer:
    metric = Faithfulness(llm=judge_llm)

    async def score(state: TaskState, target: Target) -> Score:
        if state.metadata.get('kind') == 'negative':
            return Score.unscored(explanation='Nothing to score, negative sample.')

        return await _ragas_score(
            metric,
            user_input=state.input_text,
            retrieved_contexts=state.metadata.get('chunks'),
            response=state.output.completion
        )

    return score

@scorer(metrics=[mean(), stderr()])
def factual_correctness() -> Scorer:
    metric = FactualCorrectness(llm=judge_llm)

    async def score(state: TaskState, target: Target) -> Score:
        return await _ragas_score(
            metric,
            response=state.output.completion,
            reference=target.text
        )
    return score

