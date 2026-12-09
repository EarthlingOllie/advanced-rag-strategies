import bm25s
import numpy as np
import Stemmer

from litellm import rerank
from .enums import RetrieverEnum
from .ingester import Ingester
from .model import model_router
from .strategy import Strategy


def bm25_tokenizer(texts: list[str]):
    return bm25s.tokenize(
        texts,
        stopwords='en',
        stemmer=Stemmer.Stemmer('english'),
        show_progress=False
    )

def reciprocal_rank_fusion(*rankings: list[int], rrf_k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking, start=1):
            scores[index] = scores.get(index, 0.0) + 1 / (rrf_k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:

    def __init__(self, document: str, strategy: Strategy):
        self._strategy = strategy
        index = Ingester().ingest_document(document, strategy)
        self.chunks: list[str] = index['chunks']
        self.enriched_chunks: list[str] = index['enriched_chunks']
        self.vectors: list = np.asarray(index['vectors'])
        self._bm25 = bm25s.BM25()
        self._bm25.index(
            bm25_tokenizer(self.enriched_chunks),
            show_progress=False
        )

    def retrieve(self, query: str) -> list[str]:
        if self._strategy.query_transform:
            query = self._transform_query(query)

        candidates = self._rank(query)[: self._strategy.k * 4 if self._strategy.reranker_model else self._strategy.k]
        if self._strategy.reranker_model is not None:
            candidates = self._rerank(query, candidates)
        return [self.chunks[index] for index in candidates[:self._strategy.k]]

    def _rank(self, query: str) -> list[int]:
        match self._strategy.retriever:
            case RetrieverEnum.DENSE: return self._dense(query)
            case RetrieverEnum.SPARSE: return self._sparse(query)
            case RetrieverEnum.HYBRID: return self._hybrid(query)
            case other: raise ValueError(f'Unrecognised retriever: {other}')

    def _rerank(self, query: str, candidates: list[int]) -> list[int]:
        response = rerank(
            model=self._strategy.reranker_model,
            query=query,
            documents=[self.enriched_chunks[index] for index in candidates],
            top_n=self._strategy.k,
        )

        return [candidates[result['index']] for result in response.results]

    def _dense(self, query: str) -> list[int]:
        scores = self.vectors @ self._embed_query(query)
        return np.argsort(scores)[::-1].tolist()

    def _sparse(self, query: str) -> list[int]:
        ids, _scores = self._bm25.retrieve(
            bm25_tokenizer([query]), k=len(self.enriched_chunks), show_progress=False
        )
        return ids[0].tolist()

    def _hybrid(self, query: str) -> list[int]:
        return reciprocal_rank_fusion(self._dense(query), self._sparse(query))

    def _embed_query(self, query: str):
        response = model_router.embedding(
            model=self._strategy.embeddings_model,
            input=[query],
        )

        return response.data[0]['embedding']

    def _transform_query(self, query: str) -> str:
        response = model_router.completion(
            model='claude-haiku-5-5',
            max_tokens=200,
            messages=[{
                'role': 'system',
                'content': self._strategy.query_transform,
            }, {
                'role': 'user',
                'content': query
            }])
        return response.choices[0].message.content


