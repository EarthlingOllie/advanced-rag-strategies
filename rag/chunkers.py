from enum import Enum, member

def fixed_size(document: str, size: int, overlap: int) -> list[str]:
    return [document[i:i + size] for i in range(0, len(document), size - overlap)]

def recursive_structurally_aware(document: str, separators: list[str], size: int) -> list[str]:

    def split(doc: str, seps: list[str]) -> list[str]:
        if len(doc) <= size or not seps:
            return [doc]

        chunks: list[str] = []
        pieces = (piece for part in doc.split(seps[0]) for piece in split(part, seps[1:]))

        for piece in pieces:
            if chunks and len(chunks[-1]) + len(piece) <= size:
                chunks[-1] += seps[0] + piece
            else:
                chunks.append(piece)

        return chunks

    return split(document, separators)

def by_section(document: str, separator: str = '\n## ') -> list[str]:
    return document.split(separator)


class Chunker(Enum):
    FIXED_SIZE = member(fixed_size)
    RECURSIVE_STRUCTURALLY_AWARE = member(recursive_structurally_aware)
    BY_SECTION = member(by_section)

    def __call__(self, document: str, **params) -> list[str]:
        return self(document, **params)

