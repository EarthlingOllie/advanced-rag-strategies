import json, re
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=True))

from ragas.embeddings import BaseRagasEmbedding

from evidence import MAX_ATTEMPTS, extract_evidence, router_complete
from rag import ROUTER

EVALS = Path(__file__).resolve().parent
HANDBOOK = EVALS.parent / 'corpus' / 'handbook.md'
OUTPUT = EVALS / 'data' / 'generated_qa.jsonl'
TESTSET_SIZE = 16

def split_sections(text: str) -> list[str]:
    sections = re.split(r'(?m)^(?=#{2,3} )', text)
    return [
        section.strip() for section in sections
        if len(section.split()) >= 30 and not section.startswith('## Table of Contents')
    ]

class RouterEmbeddings(BaseRagasEmbedding):
    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = model

    def embed_text(self, text: str, **kwargs) -> list[float]:
        response = ROUTER.embedding(model=self.model, input=[text])
        return response.data[0]['embedding']

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        response = await ROUTER.aembedding(model=self.model, input=[text])
        return response.data[0]['embedding']


def build_samples(
    rows: list[dict],
    corpus_text: str,
    complete: Callable[[str], str] = router_complete,
    max_attempts: int = MAX_ATTEMPTS,
) -> list[dict]:
    """Turn RAGAS rows into dataset samples with evidence; rows with no valid evidence are dropped."""
    samples: list[dict] = []
    for row in rows:
        kind = 'single' if row['synthesizer_name'].startswith('single_hop') else 'multi'
        evidence = extract_evidence(
            question=row['user_input'],
            answer=row['reference'],
            reference_contexts=row['reference_contexts'],
            kind=kind,
            corpus_text=corpus_text,
            complete=complete,
            max_attempts=max_attempts,
        )
        if not evidence:
            print(f'Dropped sample with no valid evidence: {row["user_input"]!r}')
            continue
        samples.append({
            'id': f'gen-{len(samples) + 1:02d}',
            'input': row['user_input'],
            'target': row['reference'],
            'metadata': {
                'kind': kind,
                'source': 'ragas',
                'evidence': evidence,
                'reference_contexts': row['reference_contexts'],
            }
        })
    return samples


def main() -> None:
    from ragas.llms import llm_factory
    from ragas.testset import TestsetGenerator
    from ragas.testset.synthesizers import MultiHopSpecificQuerySynthesizer, SingleHopSpecificQuerySynthesizer

    corpus_text = HANDBOOK.read_text()
    llm = llm_factory('ragas-judge', provider='litellm', client=ROUTER.acompletion, max_tokens=4096)
    embeddings = RouterEmbeddings(model='infinity/BAAI/bge-small-en-v1.5')
    generator = TestsetGenerator(llm=llm, embedding_model=embeddings)

    testset = generator.generate_with_chunks(
        chunks=split_sections(corpus_text),
        testset_size=TESTSET_SIZE,
        query_distribution=[
            (SingleHopSpecificQuerySynthesizer(llm=llm), 0.75),
            (MultiHopSpecificQuerySynthesizer(llm=llm), 0.25),
        ]
    )

    samples = build_samples(testset.to_list(), corpus_text)
    with OUTPUT.open('w') as file_handle:
        for sample in samples:
            file_handle.write(json.dumps(sample) + '\n')
    print(f'Wrote {len(samples)} of {TESTSET_SIZE} samples to {OUTPUT}')

if __name__ == '__main__':
    main()