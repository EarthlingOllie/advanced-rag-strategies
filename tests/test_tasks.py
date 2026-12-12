"""Gate-stage Inspect tasks (WU7). Retrieval is replaced by a stub: no Infinity, no LLM."""
import os
from pathlib import Path

os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')
os.environ.setdefault('ANTHROPIC_API_KEY', 'test-dummy')

import pytest
from inspect_ai._util.registry import registry_info
from inspect_ai.solver import solver

import rag_eval
from gate import GATED_STRATEGY, dataset_digest
from rag.models import JUDGE_MODEL

QUALITY = ['context_recall', 'context_precision', 'faithfulness', 'factual_correctness']


@solver
def stub_retrieve(strategy=None):
    async def solve(state, generate):
        return state
    return solve


@pytest.fixture
def stubbed(monkeypatch):
    seen = []

    def fake(strategy):
        seen.append(strategy)
        return stub_retrieve()

    monkeypatch.setattr(rag_eval, 'retrieve_context', fake)
    return seen


def names(items):
    return [registry_info(item).name.split('/')[-1] for item in items]


@pytest.mark.parametrize('dataset', ['handbook_qa', 'generated_qa'])
def test_retrieval_eval_scores_evidence_hit_only_without_generation(stubbed, dataset):
    task = rag_eval.retrieval_eval(dataset=dataset)
    assert stubbed == [rag_eval.STRATEGIES[GATED_STRATEGY]]
    assert names(task.scorer) == ['evidence_hit']
    assert names(list(task.solver)) == ['stub_retrieve']
    assert task.metadata == {
        'stage': 'retrieval',
        'strategy': GATED_STRATEGY,
        'dataset': dataset,
        'dataset_hash': dataset_digest(Path(rag_eval.DATA_DIR) / f'{dataset}.jsonl'),
    }


def test_quality_eval_generates_with_default_sampling_and_scores_quality_metrics(stubbed):
    task = rag_eval.quality_eval(dataset='handbook_qa')
    assert stubbed == [rag_eval.STRATEGIES[GATED_STRATEGY]]
    assert names(list(task.solver)) == ['system_message', 'stub_retrieve', 'generate']
    assert names(task.scorer) == QUALITY
    assert task.config.temperature is None and task.config.top_p is None and task.config.top_k is None
    assert task.metadata['stage'] == 'quality'
    assert task.metadata['judge_model'] == JUDGE_MODEL
    assert task.metadata['dataset_hash'] == dataset_digest(rag_eval.DATA_DIR / 'handbook_qa.jsonl')
