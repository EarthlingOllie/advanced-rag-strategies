from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.scorer import model_graded_fact
from inspect_ai.solver import generate, system_message

from .solvers import retrieve_context
from .strategies import STRATEGIES

SYSTEM_PROMPT = (
    'Answer the question using only the provided context.',
    'If the context does not contain the answer, say it is not stated in the handbook.'
)

@task
def rag_eval(strategy: str = 'hybrid') -> Task:
    return Task(
        dataset=json_dataset(f'{Path(__file__).resolve().parent.parent}/evals/data/handbook_qa.jsonl'),
        solver=[
            system_message(SYSTEM_PROMPT),
            retrieve_context(STRATEGIES[strategy]),
            generate()
        ],
        scorer=model_graded_fact(),
        metadata={'strategy': strategy}
    )