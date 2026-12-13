"""Regenerate the saved Inspect logs in tests/fixtures/logs (no network, no API key, no Infinity).

Runs the real gate-stage task builders from evals/rag_eval.py on the tiny datasets in
tests/fixtures/data, with a fake retriever (chunks come from each sample's `fixture` metadata),
the mockllm model, and stand-in quality scorers that return the outcome the fixture names:
a number, `"negative"` (unscored by design) or a judge failure reason such as `grader_failed`.

    uv run python tests/fixtures/make_logs.py
"""
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'evals'))
os.environ.setdefault('ANTHROPIC_API_KEY', 'fixture-dummy')  # scorers.py builds the judge at import
os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')

import inspect_ai.model._model as inspect_model  # noqa: E402
from inspect_ai import eval as inspect_eval  # noqa: E402
from inspect_ai.scorer import Score, Target, mean, scorer  # noqa: E402
from inspect_ai.solver import Generate, TaskState, solver  # noqa: E402

from gate import GATE_DATASETS, QUALITY_METRICS  # noqa: E402
from rag_eval import build_quality_task, build_retrieval_task  # noqa: E402

LOG_DIR = HERE / 'logs'

# mockllm counts tokens with tiktoken, which downloads its encoding; estimate offline instead.
inspect_model.count_text_tokens = lambda text: max(1, len(text) // 4)


@solver
def fake_retrieve():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        state.metadata['chunks'] = state.metadata['fixture']['chunks']
        return state
    return solve


def fake_quality_scorer(metric: str):
    @scorer(metrics=[mean()], name=metric)
    def make():
        async def score(state: TaskState, target: Target) -> Score:
            outcome = state.metadata['fixture'][metric]
            if outcome == 'negative':
                return Score.unscored(explanation='Nothing to score, negative sample.')
            if isinstance(outcome, str):
                return Score.unscored(reason=outcome, explanation=f'fixture {outcome}')
            return Score(value=outcome)
        return score
    return make()


def main() -> None:
    shutil.rmtree(LOG_DIR, ignore_errors=True)
    tasks = []
    for dataset in GATE_DATASETS:
        path = HERE / 'data' / f'{dataset}.jsonl'
        tasks.append(build_retrieval_task(dataset, path, fake_retrieve()))
        tasks.append(build_quality_task(
            dataset, path, fake_retrieve(), [fake_quality_scorer(m) for m in QUALITY_METRICS]
        ))
    logs = inspect_eval(tasks, model='mockllm/model', log_dir=str(LOG_DIR), display='none')
    assert all(log.status == 'success' for log in logs)


if __name__ == '__main__':
    main()
