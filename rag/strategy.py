from dataclasses import dataclass
from .chunkers import Chunker


@dataclass(frozen=True)
class Strategy:
    chunker: Chunker = Chunker.FIXED_SIZE
    chunk_parameters: tuple[tuple[str, object], ...] = ()
    size: int = 300
    overlap: int = 75
    enrich: bool = False
    retriever: str = 'dense'
    rerank: bool = False
    k: int = 3

    def generate_index_key(self) -> str:
        return f'c_{self.chunker}:s_{self.size}:o_{self.overlap}:e_{int(self.enrich)}'
