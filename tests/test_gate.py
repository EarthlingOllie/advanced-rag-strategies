"""Gate decision: table tests for the rules in issue #1 (WU2)."""
from dataclasses import replace

import pytest

from gate import (
    BASELINE_PATH,
    GATED_STRATEGY,
    DEFAULT_TOLERANCE,
    TOLERANCES,
    tolerance_for,
    Baseline,
    ChangeContext,
    DatasetBaseline,
    DatasetResult,
    JudgeFailure,
    RunSummary,
    SampleEvidence,
    Verdict,
    baseline_digest,
    decide,
    evidence_digest,
    should_run_evals,
)

GEN = 'anthropic/claude-sonnet-5-5'
JUDGE = 'anthropic/claude-sonnet-5-5'
QUALITY = {'context_recall': 0.80, 'context_precision': 0.70, 'faithfulness': 0.90, 'factual_correctness': 0.60}


def ev(value, evidence=('quote',)):
    return SampleEvidence(value=value, evidence_hash=evidence_digest(list(evidence)))


def make_baseline(quality=QUALITY, hits=None, dataset_hash='h1', models=(GEN, JUDGE)):
    hits = hits if hits is not None else {'a': ev(1.0), 'b': ev(0.5)}
    return Baseline(
        generation_model=models[0],
        judge_model=models[1],
        strategies={GATED_STRATEGY: {'handbook_qa': DatasetBaseline(
            dataset_hash=dataset_hash, evidence_hit=dict(hits), quality=dict(quality)
        )}},
    )


def make_run(quality=QUALITY, hits=None, dataset_hash='h1', models=(GEN, JUDGE), judge_failures=()):
    hits = hits if hits is not None else {'a': ev(1.0), 'b': ev(0.5)}
    return RunSummary(
        strategy=GATED_STRATEGY,
        generation_model=models[0],
        judge_model=models[1],
        datasets={'handbook_qa': DatasetResult(
            dataset_hash=dataset_hash,
            evidence_hit=dict(hits),
            quality=dict(quality) if quality is not None else None,
            judge_failures=list(judge_failures),
        )},
    )


def retrieval_only(hits=None, dataset_hash='h1'):
    return make_run(quality=None, hits=hits, dataset_hash=dataset_hash, models=(None, None))


def ratcheted(decision, dataset='handbook_qa'):
    return decision.ratcheted_baseline.strategies[GATED_STRATEGY][dataset]


NO_CHANGE = ChangeContext(changed_paths=['rag/retriever.py'])
MODELS_ONLY = ChangeContext(changed_paths=['rag/models.py'])


def with_metric(metric, value):
    return {**QUALITY, metric: value}


# --- evidence hit ---------------------------------------------------------------

def test_evidence_regression_on_one_sample_fails():
    decision = decide(make_run(hits={'a': ev(1.0), 'b': ev(0.0)}), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert (reason.dataset, reason.sample_id, reason.metric) == ('handbook_qa', 'b', 'evidence_hit')
    assert (reason.baseline, reason.new, reason.tolerance) == (0.5, 0.0, 0.0)
    assert decision.ratcheted_baseline is None


def test_unchanged_results_pass_without_baseline_change():
    decision = decide(make_run(), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert decision.reasons == []
    assert decision.ratcheted_baseline == make_baseline()
    assert not decision.baseline_changed


def test_evidence_improvement_ratchets_per_sample():
    decision = decide(make_run(hits={'a': ev(1.0), 'b': ev(1.0)}), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).evidence_hit['b'].value == 1.0
    assert decision.baseline_changed


# --- quality tolerance and ratchet -------------------------------------------------

def test_quality_drop_within_tolerance_passes():
    decision = decide(make_run(quality=with_metric('faithfulness', 0.85)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['faithfulness'] == 0.90


def test_quality_drop_beyond_tolerance_fails_naming_baseline_new_and_tolerance():
    decision = decide(make_run(quality=with_metric('faithfulness', 0.79)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert (reason.dataset, reason.sample_id, reason.metric) == ('handbook_qa', None, 'faithfulness')
    assert (reason.baseline, reason.new, reason.tolerance) == (0.90, 0.79, DEFAULT_TOLERANCE)
    assert '0.9' in str(reason) and '0.79' in str(reason) and 'tolerance 0.1' in str(reason)


def test_tolerance_is_per_metric_with_a_default():
    assert TOLERANCES == {'factual_correctness': 0.15}
    assert DEFAULT_TOLERANCE == 0.10
    assert tolerance_for('factual_correctness') == 0.15
    assert tolerance_for('faithfulness') == 0.10


def test_factual_correctness_drop_of_0_14_passes():
    decision = decide(make_run(quality=with_metric('factual_correctness', 0.46)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['factual_correctness'] == 0.60


def test_factual_correctness_drop_of_0_16_fails_naming_its_tolerance():
    decision = decide(make_run(quality=with_metric('factual_correctness', 0.44)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert reason.metric == 'factual_correctness'
    assert (reason.baseline, reason.new, reason.tolerance) == (0.60, 0.44, 0.15)
    assert 'tolerance 0.15' in str(reason)


def test_other_metric_drop_of_0_09_passes():
    decision = decide(make_run(quality=with_metric('context_precision', 0.61)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['context_precision'] == 0.70


def test_other_metric_drop_of_0_11_fails_naming_the_default_tolerance():
    decision = decide(make_run(quality=with_metric('context_precision', 0.59)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert reason.metric == 'context_precision'
    assert reason.tolerance == 0.10
    assert 'tolerance 0.1' in str(reason)


def test_factual_correctness_ratchets_only_beyond_its_own_tolerance():
    within = decide(make_run(quality=with_metric('factual_correctness', 0.74)), make_baseline(), NO_CHANGE)
    assert ratcheted(within).quality['factual_correctness'] == 0.60
    beyond = decide(make_run(quality=with_metric('factual_correctness', 0.76)), make_baseline(), NO_CHANGE)
    assert ratcheted(beyond).quality['factual_correctness'] == 0.76


def test_quality_improvement_within_tolerance_does_not_ratchet():
    decision = decide(make_run(quality=with_metric('context_recall', 0.85)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['context_recall'] == 0.80
    assert not decision.baseline_changed


def test_quality_improvement_beyond_tolerance_ratchets():
    decision = decide(make_run(quality=with_metric('context_recall', 0.91)), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['context_recall'] == 0.91
    assert decision.baseline_changed


def test_baseline_never_moves_down_on_a_pass():
    lower = {metric: value - 0.04 for metric, value in QUALITY.items()}
    decision = decide(make_run(quality=lower), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality == QUALITY
    assert ratcheted(decision).evidence_hit == make_baseline().strategies[GATED_STRATEGY]['handbook_qa'].evidence_hit


def test_one_unscored_quality_sample_fails():
    failure = JudgeFailure(sample_id='a', metric='faithfulness', reason='grader_failed', explanation='RateLimitError')
    decision = decide(make_run(judge_failures=[failure]), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert (reason.sample_id, reason.metric) == ('a', 'faithfulness')
    assert 'grader_failed' in str(reason)


# --- re-baselines ------------------------------------------------------------------

def test_dataset_hash_change_rebaselines_quality_but_checks_existing_evidence():
    lower = with_metric('faithfulness', 0.50)
    passing = decide(make_run(quality=lower, dataset_hash='h2'), make_baseline(), NO_CHANGE)
    assert passing.verdict is Verdict.PASS
    assert ratcheted(passing).quality['faithfulness'] == 0.50
    assert ratcheted(passing).dataset_hash == 'h2'

    regressed = make_run(quality=lower, dataset_hash='h2', hits={'a': ev(0.0), 'b': ev(0.5)})
    failing = decide(regressed, make_baseline(), NO_CHANGE)
    assert failing.verdict is Verdict.FAIL
    assert [(r.sample_id, r.metric) for r in failing.reasons] == [('a', 'evidence_hit')]


def test_new_samples_set_their_own_baseline_even_if_they_miss():
    hits = {'a': ev(1.0), 'b': ev(0.5), 'c': ev(0.0)}
    decision = decide(make_run(hits=hits, dataset_hash='h2'), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).evidence_hit['c'].value == 0.0


def test_sample_with_changed_evidence_is_treated_as_new():
    hits = {'a': ev(1.0), 'b': ev(0.0, evidence=('a different quote',))}
    decision = decide(make_run(hits=hits, dataset_hash='h2'), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).evidence_hit['b'] == ev(0.0, evidence=('a different quote',))


def test_model_id_change_rebaselines_quality():
    lower = with_metric('factual_correctness', 0.30)
    decision = decide(make_run(quality=lower, models=(GEN, 'anthropic/new-judge')), make_baseline(), MODELS_ONLY)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['factual_correctness'] == 0.30
    assert decision.ratcheted_baseline.judge_model == 'anthropic/new-judge'


BOOTSTRAP = ChangeContext(changed_paths=['rag/retriever.py'], base_has_baseline=False)


def test_first_run_with_no_baseline_sets_the_baseline():
    decision = decide(make_run(), Baseline.empty(), BOOTSTRAP)
    assert decision.verdict is Verdict.PASS
    assert decision.ratcheted_baseline == make_baseline()
    assert decision.baseline_changed


def test_bootstrap_sets_the_baseline_even_for_misses_across_both_stages():
    retrieval = decide(retrieval_only(hits={'a': ev(0.0), 'b': ev(0.5)}), Baseline.empty(), BOOTSTRAP)
    assert retrieval.verdict is Verdict.PASS
    # The quality stage ratchets on top of what the retrieval stage wrote.
    quality = decide(make_run(hits={'a': ev(0.0), 'b': ev(0.5)}), retrieval.ratcheted_baseline, BOOTSTRAP)
    assert quality.verdict is Verdict.PASS
    assert ratcheted(quality).evidence_hit['a'].value == 0.0
    assert ratcheted(quality).quality == QUALITY
    assert quality.ratcheted_baseline.judge_model == JUDGE


def test_bootstrap_allows_datasets_and_retrieval_code_together():
    change = replace(BOOTSTRAP, changed_paths=['evals/data/handbook_qa.jsonl', 'rag/retriever.py'])
    for summary in (retrieval_only(), make_run()):
        decision = decide(summary, Baseline.empty(), change)
        assert decision.verdict is Verdict.PASS


def test_removing_the_baseline_once_the_base_has_one_fails():
    decision = decide(make_run(), Baseline.empty(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert reason.metric == 'baseline_missing'


# --- change context ----------------------------------------------------------------

def test_pr_changing_datasets_and_retrieval_code_is_rejected():
    change = ChangeContext(changed_paths=['evals/data/handbook_qa.jsonl', 'rag/retriever.py'])
    decision = decide(make_run(), make_baseline(), change)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert reason.metric == 'change_scope'
    assert 'evals/data/handbook_qa.jsonl' in str(reason) and 'rag/retriever.py' in str(reason)


BOT_BASELINE_ONLY = ChangeContext(
    changed_paths=[BASELINE_PATH],
    head_is_bot=True,
    parent_passed=True,
    parent_baseline_digest='abc',
    head_baseline_digest='abc',
)


def test_bot_baseline_only_commit_with_matching_passing_parent_reuses():
    decision = decide(None, make_baseline(), BOT_BASELINE_ONLY)
    assert decision.verdict is Verdict.REUSE_PARENT
    assert decision.ratcheted_baseline is None


@pytest.mark.parametrize('change', [
    replace(BOT_BASELINE_ONLY, changed_paths=[BASELINE_PATH, 'rag/retriever.py']),
    replace(BOT_BASELINE_ONLY, head_baseline_digest='def'),
    replace(BOT_BASELINE_ONLY, parent_passed=False),
    replace(BOT_BASELINE_ONLY, head_is_bot=False),
    replace(BOT_BASELINE_ONLY, parent_baseline_digest=None, head_baseline_digest=None),
])
def test_bot_commit_touching_other_files_or_mismatched_parent_does_not_reuse(change):
    assert not change.can_reuse_parent()
    decision = decide(make_run(), make_baseline(), change)
    assert decision.verdict is Verdict.PASS
    with pytest.raises(ValueError):
        decide(None, make_baseline(), change)


# --- retrieval-only stage ------------------------------------------------------------

def test_retrieval_only_input_yields_verdict_without_quality_metrics():
    decision = decide(retrieval_only(hits={'a': ev(1.0), 'b': ev(1.0)}), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality == QUALITY
    assert ratcheted(decision).evidence_hit['b'].value == 1.0
    assert decision.ratcheted_baseline.judge_model == JUDGE

    failing = decide(retrieval_only(hits={'a': ev(0.0), 'b': ev(0.5)}), make_baseline(), NO_CHANGE)
    assert failing.verdict is Verdict.FAIL
    assert all(r.metric == 'evidence_hit' for r in failing.reasons)


def test_retrieval_only_dataset_hash_change_keeps_quality_pending_rebaseline():
    decision = decide(retrieval_only(dataset_hash='h2'), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    # The quality stage still sees the old hash, so it re-baselines quality.
    assert ratcheted(decision).dataset_hash == 'h1'


# --- serialisation and triggers --------------------------------------------------

def test_baseline_round_trips_through_json():
    baseline = make_baseline()
    text = baseline.to_json()
    assert Baseline.from_json(text) == baseline
    assert baseline_digest(baseline) == baseline_digest(Baseline.from_json(text))
    assert text.endswith('\n')


@pytest.mark.parametrize('paths, expected', [
    (['README.md'], False),
    (['docs/adr/0001-in-pr-baseline-ratchet.md'], False),
    (['rag/retriever.py'], True),
    (['evals/scorers.py'], True),
    (['evals/data/handbook_qa.jsonl'], True),
    (['corpus/handbook.md'], True),
    (['models/Dockerfile'], True),
    (['uv.lock'], True),
    (['pyproject.toml'], True),
    (['evals/gate.py'], True),
    (['evals/gate_cli.py'], True),
    (['.github/workflows/eval-gate.yml'], True),
    (['.github/workflows/models-image.yml'], True),
    (['.github/workflows/other.yml'], False),
    (['docs/eval-gate-owner-checklist.md'], False),
])
def test_should_run_evals(paths, expected):
    assert should_run_evals(paths) is expected


# --- review fixes: model-ID scope, baseline provenance, evidence resets -------------

def test_model_id_change_with_other_retrieval_code_is_rejected():
    change = ChangeContext(changed_paths=['rag/models.py', 'rag/retriever.py'])
    lower = with_metric('faithfulness', 0.50)
    decision = decide(make_run(quality=lower, models=(GEN, 'anthropic/new-judge')), make_baseline(), change)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert reason.metric == 'change_scope'
    assert 'model' in str(reason) and 'rag/retriever.py' in str(reason)


def test_model_id_change_alone_still_rebaselines():
    change = ChangeContext(changed_paths=['rag/models.py'])
    lower = with_metric('faithfulness', 0.50)
    decision = decide(make_run(quality=lower, models=(GEN, 'anthropic/new-judge')), make_baseline(), change)
    assert decision.verdict is Verdict.PASS
    assert ratcheted(decision).quality['faithfulness'] == 0.50


def test_model_file_and_code_without_a_model_id_change_is_compared_normally():
    change = ChangeContext(changed_paths=['rag/models.py', 'rag/retriever.py'])
    assert decide(make_run(), make_baseline(), change).verdict is Verdict.PASS


def test_bootstrap_allows_a_model_id_change_with_code():
    change = replace(BOOTSTRAP, changed_paths=['rag/models.py', 'rag/retriever.py'])
    assert decide(make_run(), Baseline.empty(), change).verdict is Verdict.PASS


@pytest.mark.parametrize('code', ['evals/rag_eval.py', 'evals/scorers.py'])
def test_eval_task_and_scorer_code_count_as_retrieval_code(code):
    change = ChangeContext(changed_paths=['evals/data/handbook_qa.jsonl', code])
    decision = decide(make_run(), make_baseline(), change)
    assert [r.metric for r in decision.reasons] == ['change_scope']


def test_baseline_edited_outside_the_bot_fails():
    change = replace(NO_CHANGE, baseline_edits=('abc1234 by dev@example.com',))
    decision = decide(make_run(), make_baseline(), change)
    assert decision.verdict is Verdict.FAIL
    [reason] = decision.reasons
    assert reason.metric == 'baseline_edited'
    assert 'abc1234 by dev@example.com' in str(reason) and BASELINE_PATH in str(reason)


def test_hand_written_baseline_on_bootstrap_fails_too():
    change = replace(BOOTSTRAP, baseline_edits=('abc1234 by dev@example.com',))
    decision = decide(make_run(), Baseline.empty(), change)
    assert [r.metric for r in decision.reasons] == ['baseline_edited']


def test_head_without_a_baseline_fails_even_when_compared_against_the_base():
    change = replace(NO_CHANGE, head_has_baseline=False)
    decision = decide(make_run(), make_baseline(), change)
    assert [r.metric for r in decision.reasons] == ['baseline_missing']


def test_evidence_resets_are_listed_on_a_pass():
    hits = {'a': ev(1.0), 'b': ev(0.0, evidence=('a different quote',))}
    decision = decide(make_run(hits=hits, dataset_hash='h2'), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.PASS
    [reset] = decision.evidence_resets
    assert (reset.dataset, reset.sample_id, reset.old, reset.new) == ('handbook_qa', 'b', 0.5, 0.0)
    assert str(reset) == 'handbook_qa/b evidence re-baselined: 0.5 -> 0'


def test_evidence_resets_are_listed_on_a_fail_and_new_samples_are_not_resets():
    hits = {'a': ev(0.0), 'b': ev(0.0, evidence=('x',)), 'c': ev(0.0)}
    decision = decide(make_run(hits=hits), make_baseline(), NO_CHANGE)
    assert decision.verdict is Verdict.FAIL
    assert [(r.sample_id) for r in decision.evidence_resets] == ['b']
