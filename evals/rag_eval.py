"""Inspect tasks.

- `rag_eval`: the research comparison task (any strategy, all scorers), used by compare.py.
- `retrieval_eval`, `quality_eval`: the eval gate's two stages for the gated strategy. Each
  records in its task metadata what the gate's run-summary adapter needs (stage, strategy,
  dataset, dataset hash and, for the quality stage, the judge model ID).
"""
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import Scorer
from inspect_ai.solver import Solver, generate, system_message

from gate import GATE_DATASETS, GATED_STRATEGY, dataset_digest
from rag.models import GENERATION_TEMPERATURE, JUDGE_MODEL
from scorers import evidence_hit, context_recall, context_precision, faithfulness, factual_correctness
from solvers import retrieve_context
from strategies import STRATEGIES

DATA_DIR = Path(__file__).resolve().parent / 'data'

SYSTEM_PROMPT = (
    'Answer the question using only the provided context. '
    'If the context does not contain the answer, say it is not stated in the handbook.'
)


def dataset_path(dataset: str) -> Path:
    return DATA_DIR / f'{dataset}.jsonl'


@task
def rag_eval(strategy: str = 'hybrid', dataset: str = 'handbook_qa') -> Task:
    return Task(
        dataset=json_dataset(str(dataset_path(dataset))),
        solver=[
            system_message(SYSTEM_PROMPT),
            retrieve_context(STRATEGIES[strategy]),
            generate()
        ],
        scorer=[evidence_hit(), context_recall(), context_precision(), faithfulness(), factual_correctness()],
        config=GenerateConfig(temperature=GENERATION_TEMPERATURE),
        metadata={'strategy': strategy, 'dataset': dataset}
    )


def build_retrieval_task(dataset: str, path: Path, retrieve: Solver) -> Task:
    """Retrieval stage: retrieval only, scored for evidence hit. No generation, no judge."""
    return Task(
        dataset=json_dataset(str(path)),
        solver=[retrieve],
        scorer=[evidence_hit()],
        metadata={
            'stage': 'retrieval',
            'strategy': GATED_STRATEGY,
            'dataset': dataset,
            'dataset_hash': dataset_digest(path),
        },
    )


def build_quality_task(dataset: str, path: Path, retrieve: Solver, scorers: list[Scorer]) -> Task:
    """Quality stage: retrieval, generation at temperature 0, then the four quality metrics."""
    return Task(
        dataset=json_dataset(str(path)),
        solver=[system_message(SYSTEM_PROMPT), retrieve, generate()],
        scorer=scorers,
        config=GenerateConfig(temperature=GENERATION_TEMPERATURE),
        metadata={
            'stage': 'quality',
            'strategy': GATED_STRATEGY,
            'dataset': dataset,
            'dataset_hash': dataset_digest(path),
            'judge_model': JUDGE_MODEL,
        },
    )


@task
def retrieval_eval(dataset: str = 'handbook_qa') -> Task:
    return build_retrieval_task(dataset, dataset_path(dataset), retrieve_context(STRATEGIES[GATED_STRATEGY]))


@task
def quality_eval(dataset: str = 'handbook_qa') -> Task:
    return build_quality_task(
        dataset,
        dataset_path(dataset),
        retrieve_context(STRATEGIES[GATED_STRATEGY]),
        [context_recall(), context_precision(), faithfulness(), factual_correctness()],
    )
