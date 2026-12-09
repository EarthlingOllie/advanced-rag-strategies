from rag import Strategy, ChunkerEnum, RetrieverEnum

STRATEGIES: dict[str, Strategy] = {
    'fixed-dense': Strategy(),
    'recursive': Strategy(chunker=ChunkerEnum.RECURSIVE_STRUCTURALLY_AWARE, size=500),
    'hybrid': Strategy(chunker=ChunkerEnum.RECURSIVE_STRUCTURALLY_AWARE, size=500, retriever=RetrieverEnum.HYBRID),
    'hybrid-rerank': Strategy(chunker=ChunkerEnum.RECURSIVE_STRUCTURALLY_AWARE, size=500, retriever=RetrieverEnum.HYBRID, reranker_model='infinity/cross-encoder/ms-marco-MiniLM-L-6-v2')
}