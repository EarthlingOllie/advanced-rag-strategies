"""Eval gate decision: compares a finished eval run against the committed baseline.

The gate is a pure function, `decide(run_summary, baseline, change)`, so CI and local
runs share the same pass/fail logic. Rules (issue #1, ADR-0001, ADR-0002):

- Evidence hit is compared per sample, by sample id. Any sample below its baseline
  fails the gate. A sample that is new, or whose evidence quotes changed, sets its own
  baseline, even if it misses.
- Quality metrics are compared per dataset mean. A mean more than its metric's tolerance
  (TOLERANCES, else DEFAULT_TOLERANCE; ADR-0003) below its baseline fails the gate. Any
  sample the judge failed to score fails the gate.
- On a pass the baseline ratchets: evidence hit to the new per-sample values, a quality
  metric only when it beats its baseline by more than its tolerance. The baseline never
  moves down except on a re-baseline.
- Quality metrics re-baseline (take the new values, even lower ones) when the dataset's
  hash or the generation/judge model IDs change.
- A change that touches both the eval datasets and the retrieval code is rejected, except
  on bootstrap. So is a generation/judge model-ID change together with any other retrieval
  code, since the model change would re-baseline quality over a code regression.
- The compared-against baseline is the base branch's. A PR whose own baseline differs from
  the base's because of a commit not made by the gate's bot fails (the baseline is only ever
  written by the gate); so does a PR that removes the base's baseline.
- A sample whose evidence quotes changed is listed as an evidence reset (old -> new value).
- Bootstrap: when the base branch has no committed baseline, there is nothing to compare
  against, so both stages run, every sample and metric sets its own baseline, the gate
  passes and writes the first baseline. The both-changed rejection does not apply, since
  there is no re-baseline for a code regression to hide in. Once the base has a baseline,
  a change that removes it fails the gate instead of bootstrapping again.
- A bot commit that changes only the baseline reuses its parent's result when the
  parent passed with exactly the committed baseline.

`run_summary.datasets[...].quality is None` means a retrieval-only run: the verdict
covers evidence hit only and quality baselines are left untouched.
"""
import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

# How far a quality-metric dataset mean may fall below its baseline (ADR-0003).
# factual_correctness is noisier run to run (SD of the mean shift about 0.065), so it gets more room.
DEFAULT_TOLERANCE = 0.10
TOLERANCES: dict[str, float] = {'factual_correctness': 0.15}
GATED_STRATEGY = 'hybrid'
# The datasets both gate stages run on, for the gated strategy.
GATE_DATASETS = ('handbook_qa', 'generated_qa')
QUALITY_METRICS = ('context_recall', 'context_precision', 'faithfulness', 'factual_correctness')
BASELINE_PATH = 'evals/baseline.json'

# Comparisons allow for float noise so that a drop of exactly the tolerance passes.
_EPSILON = 1e-9

# Paths that make a PR run the evals; any other PR passes the gate without running them.
# The gate's own code (evals/gate.py, gate_cli.py, run_summary.py, validation.py) is under
# evals/; its workflows are listed so that an edit to the gate itself runs the evals.
GATE_WORKFLOW_FILES = ('.github/workflows/eval-gate.yml', '.github/workflows/models-image.yml')
TRIGGER_PREFIXES = ('rag/', 'evals/', 'corpus/', 'models/')
TRIGGER_FILES = ('pyproject.toml', 'uv.lock', 'docker-compose.yml', '.python-version', *GATE_WORKFLOW_FILES)
# A PR may change datasets or retrieval code, never both.
DATASET_PREFIXES = ('evals/data/',)
RETRIEVAL_CODE_PREFIXES = ('rag/', 'corpus/', 'models/')
# The eval task wiring and scorers decide what evidence hit measures, so they count as code.
RETRIEVAL_CODE_FILES = ('evals/solvers.py', 'evals/strategies.py', 'evals/rag_eval.py', 'evals/scorers.py')
# Where the generation and judge model IDs are pinned (also retrieval code).
MODELS_FILE = 'rag/models.py'


class Verdict(str, Enum):
    PASS = 'pass'
    FAIL = 'fail'
    REUSE_PARENT = 'reuse-parent'


@dataclass(frozen=True)
class SampleEvidence:
    """Evidence hit (fraction of evidence quotes retrieved) for one sample."""
    value: float
    evidence_hash: str


@dataclass(frozen=True)
class JudgeFailure:
    sample_id: str
    metric: str
    reason: str
    explanation: str = ''


@dataclass
class DatasetResult:
    """One dataset's results in a finished eval run.

    evidence_hit: scored samples only (negatives are unscored by design); None when the
    run did not measure evidence hit.
    quality: metric -> dataset mean; None for a retrieval-only run.
    judge_failures: samples the judge failed to score (not by-design unscored ones).
    """
    dataset_hash: str
    evidence_hit: dict[str, SampleEvidence] | None = None
    quality: dict[str, float] | None = None
    judge_failures: list[JudgeFailure] = field(default_factory=list)


@dataclass
class RunSummary:
    strategy: str
    datasets: dict[str, DatasetResult]
    generation_model: str | None = None
    judge_model: str | None = None


@dataclass
class DatasetBaseline:
    """dataset_hash is the hash the quality baseline was computed on (None: no quality yet)."""
    dataset_hash: str | None = None
    evidence_hit: dict[str, SampleEvidence] = field(default_factory=dict)
    quality: dict[str, float] = field(default_factory=dict)


@dataclass
class Baseline:
    generation_model: str | None = None
    judge_model: str | None = None
    strategies: dict[str, dict[str, DatasetBaseline]] = field(default_factory=dict)

    @classmethod
    def empty(cls) -> 'Baseline':
        return cls()

    def is_empty(self) -> bool:
        return not any(self.strategies.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            'models': {'generation': self.generation_model, 'judge': self.judge_model},
            'strategies': {
                strategy: {
                    dataset: {
                        'dataset_hash': entry.dataset_hash,
                        'quality': dict(sorted(entry.quality.items())),
                        'evidence_hit': {
                            sample_id: {'value': e.value, 'evidence_hash': e.evidence_hash}
                            for sample_id, e in sorted(entry.evidence_hit.items())
                        },
                    }
                    for dataset, entry in sorted(datasets.items())
                }
                for strategy, datasets in sorted(self.strategies.items())
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> 'Baseline':
        models = data.get('models') or {}
        return cls(
            generation_model=models.get('generation'),
            judge_model=models.get('judge'),
            strategies={
                strategy: {
                    dataset: DatasetBaseline(
                        dataset_hash=entry.get('dataset_hash'),
                        quality={k: float(v) for k, v in (entry.get('quality') or {}).items()},
                        evidence_hit={
                            sample_id: SampleEvidence(float(e['value']), e['evidence_hash'])
                            for sample_id, e in (entry.get('evidence_hit') or {}).items()
                        },
                    )
                    for dataset, entry in datasets.items()
                }
                for strategy, datasets in (data.get('strategies') or {}).items()
            },
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + '\n'

    @classmethod
    def from_json(cls, text: str) -> 'Baseline':
        return cls.from_dict(json.loads(text))


def load_baseline(path: Path) -> Baseline:
    """The committed baseline, or an empty one if none has been committed yet."""
    return Baseline.from_json(path.read_text()) if path.exists() else Baseline.empty()


def baseline_digest(baseline: Baseline) -> str:
    """sha256 of the canonical baseline JSON, recorded so a bot commit can reuse its parent."""
    return hashlib.sha256(baseline.to_json().encode()).hexdigest()


def evidence_digest(evidence: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(evidence)).encode()).hexdigest()


def dataset_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tolerance_for(metric: str) -> float:
    return TOLERANCES.get(metric, DEFAULT_TOLERANCE)


def _matches(path: str, prefixes: tuple[str, ...], files: tuple[str, ...] = ()) -> bool:
    return path.startswith(prefixes) or path in files


def should_run_evals(changed_paths: list[str]) -> bool:
    return any(_matches(p, TRIGGER_PREFIXES, TRIGGER_FILES) for p in changed_paths)


@dataclass(frozen=True)
class ChangeContext:
    """What the PR's head commit changes, and what the gate recorded for its parent.

    base_has_baseline: whether the base branch has a committed baseline. False is the
    bootstrap: nothing to compare against, so the both-changed rejection does not apply.
    head_has_baseline: whether the PR head commits a baseline.
    baseline_edits: commits not made by the gate's bot that leave the head's baseline
    different from the base's (e.g. "abc1234 by dev@example.com"); any fails the gate.
    """
    changed_paths: list[str] = field(default_factory=list)
    base_has_baseline: bool = True
    head_has_baseline: bool = True
    baseline_edits: tuple[str, ...] = ()
    head_is_bot: bool = False
    parent_passed: bool = False
    parent_baseline_digest: str | None = None
    head_baseline_digest: str | None = None

    def dataset_paths(self) -> list[str]:
        return [p for p in self.changed_paths if _matches(p, DATASET_PREFIXES)]

    def retrieval_code_paths(self) -> list[str]:
        return [p for p in self.changed_paths if _matches(p, RETRIEVAL_CODE_PREFIXES, RETRIEVAL_CODE_FILES)]

    def can_reuse_parent(self) -> bool:
        return (
            self.head_is_bot
            and set(self.changed_paths) == {BASELINE_PATH}
            and self.parent_passed
            and self.parent_baseline_digest is not None
            and self.parent_baseline_digest == self.head_baseline_digest
        )


@dataclass(frozen=True)
class Reason:
    dataset: str | None
    sample_id: str | None
    metric: str
    baseline: float | None = None
    new: float | None = None
    tolerance: float | None = None
    detail: str = ''

    def __str__(self) -> str:
        where = '/'.join(x for x in (self.dataset, self.sample_id) if x is not None)
        text = f'{where} {self.metric}' if where else self.metric
        if self.baseline is not None or self.new is not None:
            text += f': baseline {_fmt(self.baseline)}, new {_fmt(self.new)}, tolerance {_fmt(self.tolerance)}'
        if self.detail:
            text += f' ({self.detail})' if self.baseline is not None or self.new is not None else f': {self.detail}'
        return text


def _fmt(value: float | None) -> str:
    return 'none' if value is None else f'{value:.4g}'


@dataclass(frozen=True)
class EvidenceReset:
    """A sample whose evidence quotes changed: its evidence hit sets a new baseline."""
    dataset: str
    sample_id: str
    old: float
    new: float

    def __str__(self) -> str:
        return f'{self.dataset}/{self.sample_id} evidence re-baselined: {_fmt(self.old)} -> {_fmt(self.new)}'


@dataclass
class Decision:
    verdict: Verdict
    reasons: list[Reason]
    ratcheted_baseline: Baseline | None
    baseline_changed: bool = False
    evidence_resets: list[EvidenceReset] = field(default_factory=list)


def decide(run_summary: RunSummary | None, baseline: Baseline, change: ChangeContext) -> Decision:
    if change.can_reuse_parent():
        return Decision(Verdict.REUSE_PARENT, [], None)

    if change.base_has_baseline and (not change.head_has_baseline or baseline.is_empty()):
        detail = (
            f'the base branch has a committed baseline but this change has none at {BASELINE_PATH}; '
            'restore it (the baseline is only ever written by the gate)'
        )
        return Decision(Verdict.FAIL, [Reason(None, None, 'baseline_missing', detail=detail)], None)

    if change.baseline_edits:
        detail = (
            f'{BASELINE_PATH} differs from the base branch\'s because of commit(s) not made by the gate: '
            f'{", ".join(change.baseline_edits)}; revert them (the baseline is only ever written by the gate)'
        )
        return Decision(Verdict.FAIL, [Reason(None, None, 'baseline_edited', detail=detail)], None)

    datasets, code = change.dataset_paths(), change.retrieval_code_paths()
    if change.base_has_baseline and datasets and code:
        detail = (
            'a PR may change the eval datasets or the retrieval code, not both; '
            f'datasets: {", ".join(datasets)}; retrieval code: {", ".join(code)}'
        )
        return Decision(Verdict.FAIL, [Reason(None, None, 'change_scope', detail=detail)], None)

    if run_summary is None:
        raise ValueError('a run summary is required unless the parent result can be reused')

    reasons: list[Reason] = []
    measures_quality = any(r.quality is not None for r in run_summary.datasets.values())
    models_changed = measures_quality and (
        (run_summary.generation_model, run_summary.judge_model)
        != (baseline.generation_model, baseline.judge_model)
    )

    other_code = [p for p in code if p != MODELS_FILE]
    had_models = (baseline.generation_model, baseline.judge_model) != (None, None)
    if change.base_has_baseline and models_changed and had_models and other_code:
        detail = (
            'a PR may change the generation/judge model IDs or the other retrieval code, not both '
            '(a model change re-baselines quality); '
            f'models: {baseline.generation_model}, {baseline.judge_model} -> '
            f'{run_summary.generation_model}, {run_summary.judge_model}; retrieval code: {", ".join(other_code)}'
        )
        return Decision(Verdict.FAIL, [Reason(None, None, 'change_scope', detail=detail)], None)

    resets: list[EvidenceReset] = []
    strategy_baseline = baseline.strategies.get(run_summary.strategy, {})
    new_strategy: dict[str, DatasetBaseline] = dict(strategy_baseline)

    for dataset, result in sorted(run_summary.datasets.items()):
        old = strategy_baseline.get(dataset, DatasetBaseline())

        evidence_hit = old.evidence_hit
        if result.evidence_hit is not None:
            evidence_hit = dict(result.evidence_hit)
            for sample_id, new in sorted(result.evidence_hit.items()):
                previous = old.evidence_hit.get(sample_id)
                if previous is None:
                    continue  # new sample: sets its own baseline
                if previous.evidence_hash != new.evidence_hash:
                    resets.append(EvidenceReset(dataset, sample_id, previous.value, new.value))
                    continue  # re-tagged sample: sets its own baseline, reported as a reset
                if new.value < previous.value - _EPSILON:
                    reasons.append(Reason(dataset, sample_id, 'evidence_hit', previous.value, new.value, 0.0))

        dataset_hash, quality = old.dataset_hash, old.quality
        if result.quality is not None:
            for failure in result.judge_failures:
                detail = failure.reason + (f': {failure.explanation}' if failure.explanation else '')
                reasons.append(Reason(dataset, failure.sample_id, failure.metric, detail=f'judge failed to score, {detail}'))

            rebaseline = models_changed or old.dataset_hash != result.dataset_hash
            dataset_hash, quality = result.dataset_hash, dict(old.quality)
            for metric, new_mean in sorted(result.quality.items()):
                previous_mean = old.quality.get(metric)
                tolerance = tolerance_for(metric)
                if new_mean is None or math.isnan(new_mean):
                    reasons.append(Reason(dataset, None, metric, previous_mean, None, tolerance, 'no mean'))
                elif rebaseline or previous_mean is None:
                    quality[metric] = new_mean
                elif new_mean < previous_mean - tolerance - _EPSILON:
                    reasons.append(Reason(dataset, None, metric, previous_mean, new_mean, tolerance))
                elif new_mean > previous_mean + tolerance + _EPSILON:
                    quality[metric] = new_mean
            if rebaseline:
                quality = {m: v for m, v in quality.items() if m in result.quality}

        new_strategy[dataset] = DatasetBaseline(dataset_hash, evidence_hit, quality)

    if reasons:
        return Decision(Verdict.FAIL, reasons, None, evidence_resets=resets)

    ratcheted = replace(baseline, strategies={**baseline.strategies, run_summary.strategy: new_strategy})
    if measures_quality:
        ratcheted.generation_model = run_summary.generation_model
        ratcheted.judge_model = run_summary.judge_model
    return Decision(Verdict.PASS, [], ratcheted, ratcheted != baseline, resets)
