"""Run-summary adapter (WU7): saved Inspect logs -> RunSummary. Logs come from
tests/fixtures/make_logs.py (real task builders, fake retriever and judge, mockllm)."""
import math
from pathlib import Path

import pytest

from gate import GATED_STRATEGY, JudgeFailure, SampleEvidence, dataset_digest, evidence_digest
from run_summary import RunSummaryError, read_stage_logs, summarize

FIXTURES = Path(__file__).resolve().parent / 'fixtures'
LOGS = FIXTURES / 'logs'


def hash_of(dataset):
    return dataset_digest(FIXTURES / 'data' / f'{dataset}.jsonl')


def test_retrieval_logs_summarise_to_per_sample_evidence_hit():
    summary = summarize(read_stage_logs(LOGS, 'retrieval'))
    assert summary.strategy == GATED_STRATEGY
    assert (summary.generation_model, summary.judge_model) == (None, None)

    handbook = summary.datasets['handbook_qa']
    assert handbook.dataset_hash == hash_of('handbook_qa')
    assert handbook.quality is None and handbook.judge_failures == []
    # The negative is unscored by design and left out.
    assert handbook.evidence_hit == {
        's1': SampleEvidence(1.0, evidence_digest(['28 days of annual leave'])),
        's2': SampleEvidence(0.5, evidence_digest(['28 days of annual leave', 'capped at 40 EUR per day'])),
    }
    assert summary.datasets['generated_qa'].evidence_hit['g1'].value == 1.0


def test_quality_logs_summarise_means_and_only_the_judges_own_failures():
    summary = summarize(read_stage_logs(LOGS, 'quality'))
    assert summary.generation_model == 'mockllm/model'
    assert summary.judge_model == 'anthropic/claude-sonnet-5-5'

    handbook = summary.datasets['handbook_qa']
    assert handbook.evidence_hit is None
    assert handbook.dataset_hash == hash_of('handbook_qa')
    # The negative's by-design unscored metrics are not judge failures; s2's grader failure is.
    assert handbook.judge_failures == [JudgeFailure('s2', 'faithfulness', 'grader_failed', 'fixture grader_failed')]
    assert handbook.quality['context_recall'] == pytest.approx(0.7)
    assert handbook.quality['faithfulness'] == pytest.approx(0.8)
    assert handbook.quality['factual_correctness'] == pytest.approx((0.8 + 0.6 + 1.0) / 3)
    assert summary.datasets['generated_qa'].quality == pytest.approx(
        {m: 0.9 for m in ('context_recall', 'context_precision', 'faithfulness', 'factual_correctness')}
    )


def _logs(stage):
    return [log.model_copy(deep=True) for log in read_stage_logs(LOGS, stage)]


def _handbook(logs):
    return next(log for log in logs if log.eval.metadata['dataset'] == 'handbook_qa')


def test_unscored_non_negative_evidence_hit_is_an_error_not_a_judge_failure():
    logs = _logs('retrieval')
    score = _handbook(logs).samples[1].scores['evidence_hit']
    score.value, score.reason = math.nan, 'invalid_sample'
    with pytest.raises(RunSummaryError, match='invalid_sample'):
        summarize(logs)


def test_unscored_quality_sample_without_judge_reason_is_an_error():
    logs = _logs('quality')
    sample = next(s for s in _handbook(logs).samples if s.id == 's1')
    sample.scores['context_recall'].value = math.nan
    with pytest.raises(RunSummaryError, match='s1: context_recall'):
        summarize(logs)


def test_incomplete_run_is_an_error():
    logs = _logs('quality')
    _handbook(logs).status = 'error'
    with pytest.raises(RunSummaryError, match='did not complete'):
        summarize(logs)


def test_missing_dataset_is_an_error():
    logs = [log for log in _logs('retrieval') if log.eval.metadata['dataset'] == 'handbook_qa']
    with pytest.raises(RunSummaryError, match='generated_qa'):
        summarize(logs)


def test_mixed_stages_are_an_error():
    with pytest.raises(RunSummaryError, match='one gate stage'):
        summarize(_logs('retrieval') + _logs('quality'))


def test_duplicate_sample_ids_are_an_error_not_collapsed():
    logs = _logs('retrieval')
    handbook = _handbook(logs)
    handbook.samples.append(handbook.samples[0].model_copy(deep=True))
    with pytest.raises(RunSummaryError, match='more than once'):
        summarize(logs)


def test_datasets_outside_the_gate_are_an_error():
    logs = _logs('retrieval')
    extra = _handbook(logs).model_copy(deep=True)
    extra.eval.metadata['dataset'] = 'stray_qa'
    with pytest.raises(RunSummaryError, match='stray_qa'):
        summarize(logs + [extra])


def test_read_stage_logs_keeps_only_the_gate_datasets():
    logs = read_stage_logs(LOGS, 'retrieval', datasets=('handbook_qa',))
    assert [log.eval.metadata['dataset'] for log in logs] == ['handbook_qa']


def test_logs_from_different_runs_are_an_error():
    logs = _logs('retrieval')
    _handbook(logs).eval.run_id = 'another-run'
    with pytest.raises(RunSummaryError, match='one run'):
        summarize(logs)


@pytest.mark.parametrize('metadata', [None, {'stage': 'retrieval', 'strategy': 'hybrid'}])
def test_missing_task_metadata_is_an_error(metadata):
    logs = _logs('retrieval')
    _handbook(logs).eval.metadata = metadata
    with pytest.raises(RunSummaryError):
        summarize(logs)
