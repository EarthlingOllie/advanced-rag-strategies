import hashlib, pickle
from pathlib import Path
from .chunkers import Chunker
from .model import model_router
from .strategy import Strategy


class Ingester:

    def ingest_document(self, document: str, strategy: Strategy):
        project_dir = Path(__file__).resolve().parent.parent
        path = Path(f'{project_dir}/cache/{hashlib.md5(document.encode()).hexdigest()}/{strategy.generate_index_key()}.pkl')
        if path.exists():
            with open(path, 'rb') as file:
                return pickle.load(file)

        chunks: list[str] = Chunker().chunk(document, strategy)

        enriched_chunks: list[str] = chunks
        if strategy.enrich_chunks:
            enriched_chunks = self._enrich_semantically(document, chunks)

        index = {
            'chunks': chunks,
            'enriched_chunks': enriched_chunks,
            'vectors': self._embed_vectors(enriched_chunks, strategy)
        }

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(index))
        return index

    def _enrich_semantically(self, document: str, chunks: list[str]) -> list[str]:

        enriched_chunks = []

        for chunk in chunks:
            response = model_router.completion(
                model='claude-haiku-5-5',
                max_tokens=250,
                messages=[{
                    'role': 'system',
                    'content': f'<document>\n{document}\n</document>\n\nWrite one or two sentences that situate the following chunk within the document and its section, the goal is to improve search retrieval. Answer only with those sentences.',
                    'cache_control': { 'type': 'ephemeral' },
                }, {
                    'role': 'user',
                    'content': f'<chunk>\n{chunk}\n</chunk>'
                }],
            )

            enriched_chunks.append(f'{response.choices[0].message.content}\n\n{chunk}')
        return enriched_chunks

    def _embed_vectors(self, chunks: list[str], strategy: Strategy) -> list:

        response = model_router.embedding(
            model=strategy.embeddings_model,
            input=chunks
        )

        return [embed['embedding'] for embed in response.data]