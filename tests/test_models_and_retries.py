"""Model pinning and transport-error retries (WU6). No network: litellm.acompletion is mocked."""
import asyncio
from unittest import mock

import litellm
import pytest

from rag import models
from rag.router import ROUTER


def test_judge_route_uses_pinned_model():
    judge = [d for d in ROUTER.model_list if d['model_name'] == 'ragas-judge']
    assert [d['litellm_params']['model'] for d in judge] == [models.JUDGE_MODEL]


def test_no_sampling_parameters_are_pinned():
    # The pinned Claude models reject non-default temperature/top_p (see rag.models).
    assert not [name for name in vars(models) if 'TEMPERATURE' in name or 'TOP_P' in name]


def test_router_disables_cooldowns():
    assert ROUTER.disable_cooldowns is True


def _rate_limit():
    return litellm.RateLimitError(message='rate limited', llm_provider='anthropic', model='m')


def _timeout():
    return litellm.Timeout(message='timed out', llm_provider='anthropic', model='m')


def _bad_request():
    return litellm.BadRequestError(message='bad', llm_provider='anthropic', model='m')


def _auth():
    return litellm.AuthenticationError(message='no key', llm_provider='anthropic', model='m')


def _run(errors):
    """Call the judge route; the mocked provider raises `errors` in turn, then succeeds."""
    calls = []

    async def fake_acompletion(*args, **kwargs):
        calls.append(kwargs.get('model'))
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return litellm.ModelResponse(choices=[{'message': {'role': 'assistant', 'content': 'ok'}}])

    async def call():
        return await ROUTER.acompletion(model='ragas-judge', messages=[{'role': 'user', 'content': 'q'}])

    # ROUTER's own disable_cooldowns setting is used, not patched: see the cooldown test below.
    with (
        mock.patch('litellm.acompletion', fake_acompletion),
        mock.patch.object(ROUTER, 'retry_after', 0),
    ):
        try:
            return asyncio.run(call()), calls
        except Exception as error:
            return error, calls


@pytest.mark.parametrize('make_error', [_rate_limit, _timeout])
def test_transport_errors_are_retried_then_succeed(make_error):
    result, calls = _run([make_error() for _ in range(models.TRANSPORT_RETRIES)])
    assert isinstance(result, litellm.ModelResponse)
    assert len(calls) == models.TRANSPORT_RETRIES + 1
    assert set(calls) == {models.JUDGE_MODEL}


def test_transport_errors_give_up_after_retries():
    result, calls = _run([_rate_limit() for _ in range(models.TRANSPORT_RETRIES + 1)])
    assert isinstance(result, litellm.RateLimitError)
    assert len(calls) == models.TRANSPORT_RETRIES + 1


@pytest.mark.parametrize('make_error', [_bad_request, _auth])
def test_other_errors_are_not_retried(make_error):
    result, calls = _run([make_error()])
    assert isinstance(result, type(make_error()))
    assert len(calls) == 1


def test_exhausted_retries_do_not_cool_down_the_judge():
    """After the judge exhausts its retries, the next judge call still reaches the provider."""
    for _ in range(3):
        result, _ = _run([_rate_limit() for _ in range(models.TRANSPORT_RETRIES + 1)])
        assert isinstance(result, litellm.RateLimitError)
    result, calls = _run([])
    assert isinstance(result, litellm.ModelResponse)
    assert calls == [models.JUDGE_MODEL]
