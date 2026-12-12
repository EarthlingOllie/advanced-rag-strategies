"""Run-summary adapter: turns a gate stage's finished Inspect logs into a `gate.RunSummary`.

Each stage writes one log per dataset; the task metadata (see rag_eval.py) names the stage,
strategy, dataset, dataset hash and judge model. Unscored samples are sorted three ways:

- by design (negatives have nothing to retrieve or to judge, reason None): left out;
- the judge's own scoring failures (reason `grader_failed` / `scoring_failed`): recorded as
  `judge_failures`, which fail the gate (ADR-0002);
- anything else (an invalid sample, a missing score, a failed run): not a judge failure and
  not something the gate can rule on, so `RunSummaryError` is raised and the run errors out.

The logs must come from one Inspect run (one `eval()` call), cover exactly the gate datasets,
and score each sample once: a repeated sample id (epochs > 1) is an error, not a silent overwrite.
"""
import math
from pathlib import Path

from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log

from gate import (
    GATE_DATASETS,
    QUALITY_METRICS,
    DatasetResult,
    JudgeFailure,
    RunSummary,
    SampleEvidence,
    evidence_digest,
)

STAGES = ('retrieval', 'quality')
JUDGE_FAILURE_REASONS = frozenset({'grader_failed', 'scoring_failed'})


class RunSummaryError(Exception):
    """The logs cannot be summarised for the gate (incomplete run, unexpected unscored sample)."""


def _is_unscored(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _metadata(log: EvalLog) -> dict:
    return log.eval.metadata or {}


def _required(log: EvalLog, key: str) -> str:
    value = _metadata(log).get(key)
    if not value:
        raise RunSummaryError(f'eval log {log.location or log.eval.task}: task metadata has no {key!r}')
    return value


def _evidence_result(log: EvalLog, dataset: str) -> dict[str, SampleEvidence]:
    hits: dict[str, SampleEvidence] = {}
    seen: set[str] = set()
    for sample in log.samples or []:
        sample_id = str(sample.id)
        if sample_id in seen:
            raise RunSummaryError(f'{dataset}/{sample_id}: scored more than once (epochs > 1 is not supported)')
        seen.add(sample_id)
        score = (sample.scores or {}).get('evidence_hit')
        if score is None:
            raise RunSummaryError(f'{dataset}/{sample_id}: no evidence_hit score')
        if _is_unscored(score.value):
            if score.reason is None and sample.metadata.get('kind') == 'negative':
                continue
            raise RunSummaryError(
                f'{dataset}/{sample_id}: evidence_hit unscored ({score.reason}): {score.explanation}'
            )
        evidence = sample.metadata.get('evidence') or []
        hits[sample_id] = SampleEvidence(float(score.value), evidence_digest(evidence))
    return hits


def _quality_result(log: EvalLog, dataset: str) -> tuple[dict[str, float], list[JudgeFailure]]:
    values: dict[str, list[float]] = {metric: [] for metric in QUALITY_METRICS}
    failures: list[JudgeFailure] = []
    for sample in log.samples or []:
        sample_id = str(sample.id)
        for metric in QUALITY_METRICS:
            score = (sample.scores or {}).get(metric)
            if score is None:
                raise RunSummaryError(f'{dataset}/{sample_id}: no {metric} score')
            if not _is_unscored(score.value):
                values[metric].append(float(score.value))
            elif score.reason in JUDGE_FAILURE_REASONS:
                failures.append(JudgeFailure(sample_id, metric, score.reason, score.explanation or ''))
            elif score.reason is None and sample.metadata.get('kind') == 'negative':
                continue
            else:
                raise RunSummaryError(
                    f'{dataset}/{sample_id}: {metric} unscored ({score.reason}): {score.explanation}'
                )
    means = {m: (sum(v) / len(v) if v else math.nan) for m, v in values.items()}
    return means, failures


def summarize(logs: list[EvalLog], datasets: tuple[str, ...] = GATE_DATASETS) -> RunSummary:
    """One stage's logs (one per dataset) as a RunSummary for `gate.decide`."""
    if not logs:
        raise RunSummaryError('no eval logs to summarise')

    stages = {_metadata(log).get('stage') for log in logs}
    strategies = {_metadata(log).get('strategy') for log in logs}
    if len(stages) != 1 or not stages <= set(STAGES):
        raise RunSummaryError(f'logs must come from one gate stage, found {sorted(map(str, stages))}')
    if len(strategies) != 1:
        raise RunSummaryError(f'logs must come from one strategy, found {sorted(map(str, strategies))}')
    [stage], [strategy] = stages, strategies
    if len({log.eval.run_id for log in logs}) != 1:
        raise RunSummaryError('logs must come from one run of the stage; re-run it or point --log-dir at one run')

    results: dict[str, DatasetResult] = {}
    generation_models, judge_models = set(), set()
    for log in logs:
        dataset = _required(log, 'dataset')
        if dataset not in datasets:
            raise RunSummaryError(f'{dataset}: not a gate dataset (expected {", ".join(datasets)})')
        if log.status != 'success':
            raise RunSummaryError(f'{dataset}: eval run did not complete (status {log.status})')
        if dataset in results:
            raise RunSummaryError(f'{dataset}: more than one log')
        result = DatasetResult(dataset_hash=_required(log, 'dataset_hash'))
        if stage == 'retrieval':
            result.evidence_hit = _evidence_result(log, dataset)
        else:
            result.quality, result.judge_failures = _quality_result(log, dataset)
            generation_models.add(log.eval.model)
            judge_models.add(_metadata(log).get('judge_model'))
        results[dataset] = result

    missing = [d for d in datasets if d not in results]
    if missing:
        raise RunSummaryError(f'no {stage}-stage log for dataset(s): {", ".join(missing)}')
    if len(generation_models) > 1 or len(judge_models) > 1:
        raise RunSummaryError('logs disagree on the generation or judge model')

    return RunSummary(
        strategy=strategy,
        datasets=results,
        generation_model=next(iter(generation_models), None),
        judge_model=next(iter(judge_models), None),
    )


def read_stage_logs(log_dir: Path, stage: str, datasets: tuple[str, ...] = GATE_DATASETS) -> list[EvalLog]:
    """The newest log per gate dataset for `stage` in `log_dir` (other datasets are ignored)."""
    newest: dict[str, tuple[str, object]] = {}
    for info in list_eval_logs(str(log_dir)):
        header = read_eval_log(info, header_only=True)
        metadata = header.eval.metadata or {}
        if metadata.get('stage') != stage:
            continue
        dataset = metadata.get('dataset')
        if dataset not in datasets:
            continue
        if dataset not in newest or header.eval.created > newest[dataset][0]:
            newest[dataset] = (header.eval.created, info)
    return [read_eval_log(info) for _, info in newest.values()]
