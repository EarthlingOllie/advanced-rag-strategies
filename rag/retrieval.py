import numpy as np

from .strategy import Strategy
from .ingestion import Ingester


class Retriever:

    def __init__(self, document: str, strategy: Strategy):
        self.strategy = strategy
        index = Ingester.ingest_document(document, strategy)
        self.chunks: list[str] = index['chunks']
        self.enriched_chunks: list[str] = index['enriched_chunks']
        self.vectors: list = np.asarray(index['vectors'])

    def retrieve(self, query: str) -> list[str]:
        candidates = self._rank()[: self.strategy.k * 4 if self.strategy.rerank else self.strategy.k]
        if self.strategy.rerank:
            candidates = self._rerank(query, candidates)
        return [self.chunks[index] for index, candidate in candidates[:self.strategy.k]]


    def _rank(self, query: str) -> list[str]:
        match self.strategy.retriever:
            case 'dense': return self._dense(query)
            case 'bm25': return self._sparse(query)
            case 'hybrid': return self._hybrid(query)
            case other: raise ValueError(f'Unrecognised retriever: {other}')

    def _rerank(self, query: str, candidates: list[str]) -> list[str]:
        pass

    def _dense(self, query: str) -> list[str]:
        pass

    def _sparse(self, query: str) -> list[str]:
        pass

    def _hybrid(self, query: str) -> list[str]:
        pass