"""Evidence hit (WU3) and judge-failure surfacing (ADR-0002). No LLM calls are made."""
import asyncio
import math
import os
from types import SimpleNamespace

os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')  # importing ragas must not phone home
os.environ.setdefault('ANTHROPIC_API_KEY', 'test-dummy')

import litellm
import pytest
from inspect_ai.scorer import Target

import scorers


def _evidence_hit(metadata):
    state = SimpleNamespace(metadata=metadata)
    return asyncio.run(scorers.evidence_hit()(state, Target('')))


CHUNKS = ['Staff get 25 days of annual leave.', 'Sabbaticals last up to three months.']


def test_generated_sample_with_evidence_is_scored():
    score = _evidence_hit({
        'source': 'ragas', 'kind': 'single', 'chunks': CHUNKS,
        'evidence': ['25 days of annual leave', 'not in any chunk'],
    })
    assert score.value == 0.5


def test_hand_written_sample_is_scored():
    score = _evidence_hit({'kind': 'single', 'chunks': CHUNKS, 'evidence': ['up to three months']})
    assert score.value == 1.0


def test_negative_sample_stays_unscored():
    score = _evidence_hit({'kind': 'negative', 'chunks': CHUNKS, 'evidence': []})
    assert math.isnan(score.value) and score.reason is None


@pytest.mark.parametrize('source', ['ragas', None])
def test_non_negative_without_evidence_is_invalid(source):
    score = _evidence_hit({'source': source, 'kind': 'single', 'chunks': CHUNKS, 'evidence': []})
    assert math.isnan(score.value) and score.reason == 'invalid_sample'


class _Metric:
    def __init__(self, outcome):
        self.outcome = outcome

    async def ascore(self, **inputs):
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return SimpleNamespace(value=self.outcome)


@pytest.mark.parametrize('outcome, reason', [
    (litellm.RateLimitError(message='rl', llm_provider='anthropic', model='m'), 'grader_failed'),
    (ValueError('unparseable judge output'), 'grader_failed'),
    (math.nan, 'scoring_failed'),
    (None, 'scoring_failed'),
])
def test_judge_failures_surface_as_unscored(outcome, reason):
    score = asyncio.run(scorers._ragas_score(_Metric(outcome)))
    assert math.isnan(score.value) and score.reason == reason


def test_judge_value_passes_through():
    assert asyncio.run(scorers._ragas_score(_Metric(0.75))).value == 0.75


def test_judge_sends_no_sampling_parameters():
    """The judge call that reaches the provider carries no temperature/top_p/top_k (litellm is
    mocked): the pinned model rejects non-default values, and ragas would otherwise send them."""
    from unittest import mock

    from pydantic import BaseModel

    from rag.models import JUDGE_MODEL

    class Answer(BaseModel):
        text: str

    calls = []

    async def fake_acompletion(*args, **kwargs):
        calls.append(kwargs)
        return litellm.ModelResponse(
            model=kwargs.get('model'),
            choices=[{'message': {'role': 'assistant', 'content': '{"text": "ok"}'}}],
        )

    with mock.patch('litellm.acompletion', fake_acompletion):
        result = asyncio.run(scorers.judge_llm.agenerate('Say ok.', Answer))

    assert result.text == 'ok'
    assert calls and all(c['model'] == JUDGE_MODEL for c in calls)
    assert not [key for c in calls for key in scorers.SAMPLING_PARAMS if key in c]


def test_judge_max_tokens_raised_above_ragas_default():
    # ragas defaults to 1024, which truncated structured judge output (IncompleteOutputException).
    assert scorers.judge_llm.model_args['max_tokens'] == 4096
