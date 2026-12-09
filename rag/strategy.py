import hashlib

from dataclasses import dataclass

from .enums import ChunkerEnum, RetrieverEnum


@dataclass(frozen=True)
class Strategy:
    chunker: ChunkerEnum = ChunkerEnum.FIXED_SIZE
    size: int = 300
    overlap: int = 75
    separators: tuple[str, ...] = ('\n## ', '\n### ', '\n', '. ')
    enrich_chunks: bool = False
    embeddings_model: str = 'infinity/BAAI/bge-small-en-v1.5'
    query_transform: str | None = None
    retriever: RetrieverEnum = RetrieverEnum.DENSE
    reranker_model: str | None = None
    k: int = 3

    def generate_index_key(self) -> str:
        return f'em_{self.embeddings_model.replace('/', '_')}:c_{str(self.chunker)}:sz_{self.size}:o_{self.overlap}:sp_{hashlib.md5('-'.join(self.separators).encode()).hexdigest()[:8]}:e_{int(self.enrich_chunks)}'
