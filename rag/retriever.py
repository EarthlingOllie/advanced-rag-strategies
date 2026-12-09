import bm25s
import numpy as np
import Stemmer

from litellm import completion, embedding, rerank
from .enums import RetrieverEnum
from .ingester import Ingester
from .strategy import Strategy


def bm25_tokenizer(texts: list[str]):
    return bm25s.tokenize(
        texts,
        stopwords='en',
        stemmer=Stemmer.Stemmer('english'),
        show_progress=False
    )

def reciprocal_rank_fusion(*rankings: list[str], rrf_k: int = 60):
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            scores[index] = scores.get(index, 0.0) + 1 / (rrf_k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:

    def __init__(self, document: str, strategy: Strategy):
        self._strategy = strategy
        index = Ingester(self._strategy).ingest_document(document, strategy)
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
        return [self.chunks[index] for index, candidate in candidates[:self._strategy.k]]

    def _rank(self, query: str) -> list[str]:
        match self._strategy.retriever:
            case RetrieverEnum.DENSE: return self._dense(query)
            case RetrieverEnum.SPARSE: return self._sparse(query)
            case RetrieverEnum.HYBRID: return self._hybrid(query)
            case other: raise ValueError(f'Unrecognised retriever: {other}')

    def _rerank(self, query: str, candidates: list[str]) -> list[str]:
        response = rerank(
            model=self._strategy.reranker_model,
            query=query,
            documents=candidates,
            top_n=self._strategy.k,
        )

        return response.results

    def _dense(self, query: str) -> list[str]:
        scores = self.vectors @ self._embed_query(query)
        return np.argsort(scores)[::-1].tolist()

    def _sparse(self, query: str) -> list[str]:
        ids, _scores = self._bm25.retrieve(
            bm25_tokenizer([query]), k=len(self.enriched_chunks), show_progress=False
        )
        return ids[0].tolist()

    def _hybrid(self, query: str) -> list[str]:
        return reciprocal_rank_fusion(self._dense(query), self._sparse(query))

    def _embed_query(self, query: str):
        response = embedding(
            model=self._strategy.embeddings_model,
            input=[query],
            **Ingester(self._strategy)._base(self._strategy.embeddings_model)
        )

        return response.data[0]['embedding']

    def _transform_query(self, query: str) -> str:
        response = completion(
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


