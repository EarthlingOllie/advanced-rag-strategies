import hashlib
import pickle
from litellm import completion, embedding
from pathlib import Path
from .strategy import Strategy


class Ingester:
    def ingest_document(self, document: str, strategy: Strategy):
        path = Path(f'cache/{hashlib.md5(document.encode()).hexdigest()}/{strategy.generate_index_key()}.pkl')
        if path.exists():
            with open(path, 'rb') as file:
                return pickle.load(file)

        chunks: list[str] = strategy.chunker(document, **dict(strategy.chunk_parameters))

        enriched_chunks: list[str] = chunks
        if strategy.enrich:
            enriched_chunks = self._enrich_semantically(document, chunks)

        index = {
            'chunks': chunks,
            'enriched_chunks': enriched_chunks,
            'vectors': self._embed_vectors(enriched_chunks)
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(index))
        return index

    def _enrich_semantically(self, document: str, chunks: list[str]) -> list[str]:

        enriched_chunks = []

        for chunk in chunks:
            response = completion(
                model='claude-haiku-5-5',
                max_tokens=16000,
                messages=[{
                    'type': 'text',
                    'text': f'<document>\n{document}\n</document>',
                    'cache_control': { 'type': 'ephemeral' },
                }, {
                    'type': 'text',
                    'text': f'<chunk>\n{chunk}\n</chunk>\n\nWrite one or two sentences that situate this chunk within the document and its section, the goal is to improve search retrieval. Answer only with those sentences.'
                }],
            )

            enriched_chunks.append(f'{response.choices[0].message.content}\n\n{chunk}')
        return enriched_chunks

    def _embed_vectors(self, chunks: list[str]) -> list:

        response = embedding(
            model='fastembed/BAAI/bge-small-en-v1.5',
            input=chunks
        )

        return [embed['embedding'] for embed in response.data]