
from rag.strategy import Strategy
from .enums import ChunkerEnum

class Chunker:
    def chunk(self, document: str, strategy: Strategy) -> list[str]:
        match(strategy.chunker):
            case ChunkerEnum.FIXED_SIZE:
                chunks = self.fixed_size(document, strategy)
            case ChunkerEnum.RECURSIVE_STRUCTURALLY_AWARE:
                chunks = self.recursive_structurally_aware(document, strategy)
            case ChunkerEnum.BY_SECTION:
                chunks = self.by_section(document, strategy)
            case other:
                raise ValueError(f'Unrecognised chunker: {other}')

        return [chunk for chunk in chunks if chunk.strip()]

    def fixed_size(self, document: str, strategy: Strategy) -> list[str]:
        return [document[i:i + strategy.size] for i in range(0, len(document), strategy.size - strategy.overlap)]

    def recursive_structurally_aware(self, document: str, strategy: Strategy) -> list[str]:

        def split(doc: str, seps: tuple[str, ...]) -> list[str]:
            if len(doc) <= strategy.size or not seps:
                return [doc]

            chunks: list[str] = []
            pieces = (piece for part in doc.split(seps[0]) for piece in split(part, seps[1:]))

            for piece in pieces:
                if chunks and len(chunks[-1]) + len(piece) + len(seps[0]) <= strategy.size:
                    chunks[-1] += seps[0] + piece
                else:
                    chunks.append(piece)

            return chunks

        return split(document, strategy.separators)

    def by_section(self, document: str, strategy: Strategy) -> list[str]:
        separator = strategy.separators[0]
        marker = separator.lstrip('\n')
        first, *sections = document.split(separator)
        return [first] + [marker + section for section in sections]