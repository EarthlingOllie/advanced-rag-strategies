import json, re
from pathlib import Path

from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(usecwd=True))

from ragas.embeddings import BaseRagasEmbedding
from ragas.llms import llm_factory
from ragas.testset import TestsetGenerator
from ragas.testset.synthesizers import MultiHopSpecificQuerySynthesizer, SingleHopSpecificQuerySynthesizer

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


def main() -> None:
    llm = llm_factory('ragas-judge', provider='litellm', client=ROUTER.acompletion, max_tokens=4096)
    embeddings = RouterEmbeddings(model='infinity/BAAI/bge-small-en-v1.5')
    generator = TestsetGenerator(llm=llm, embedding_model=embeddings)

    testset = generator.generate_with_chunks(
        chunks=split_sections(HANDBOOK.read_text()),
        testset_size=TESTSET_SIZE,
        query_distribution=[
            (SingleHopSpecificQuerySynthesizer(llm=llm), 0.75),
            (MultiHopSpecificQuerySynthesizer(llm=llm), 0.25),
        ]
    )

    with OUTPUT.open('w') as file_handle:
        for index, row in enumerate(testset.to_list(), start=1):
            sample = {
                'id': f'gen-{index:02d}',
                'input': row['user_input'],
                'target': row['reference'],
                'metadata': {
                    'kind': 'single' if row['synthesizer_name'].startswith('single_hop') else 'multi',
                    'source': 'ragas',
                    'evidence': [],
                    'reference_contexts': row['reference_contexts'],
                }
            }
            file_handle.write(json.dumps(sample) + '\n')
    print(f'Wrote {TESTSET_SIZE} samples to {OUTPUT}')

if __name__ == '__main__':
    main()