from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import json_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import generate, system_message

from rag.models import GENERATION_TEMPERATURE
from scorers import evidence_hit, context_recall, context_precision, faithfulness, factual_correctness
from solvers import retrieve_context
from strategies import STRATEGIES

SYSTEM_PROMPT = (
    'Answer the question using only the provided context. '
    'If the context does not contain the answer, say it is not stated in the handbook.'
)

@task
def rag_eval(strategy: str = 'hybrid', dataset: str = 'handbook_qa') -> Task:
    return Task(
        dataset=json_dataset(f'{Path(__file__).resolve().parent}/data/{dataset}.jsonl'),
        solver=[
            system_message(SYSTEM_PROMPT),
            retrieve_context(STRATEGIES[strategy]),
            generate()
        ],
        scorer=[evidence_hit(), context_recall(), context_precision(), faithfulness(), factual_correctness()],
        config=GenerateConfig(temperature=GENERATION_TEMPERATURE),
        metadata={'strategy': strategy, 'dataset': dataset}
    )