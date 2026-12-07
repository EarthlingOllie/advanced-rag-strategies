import litellm
from litellm import CustomLLM, EmbeddingResponse
from litellm.types.utils import Embedding, Usage
from fastembed import TextEmbedding

class FastEmbedProvider(CustomLLM):
    def __init__(self):
        super().__init__()
        self._models = {}

    def _get_model(self, model_name: str) -> TextEmbedding:
        clean_name = model_name.removeprefix('fastembed/')
        if clean_name not in self._models:
            self._models[clean_name] = TextEmbedding(model_name=clean_name)
        return self._models[clean_name]

    def embedding(
        self,
        model: str,
        input: list,
        **kwargs
    ) -> EmbeddingResponse:
        embed_model = self._get_model(model)

        texts = [input] if isinstance(input, str) else input
        vectors = list(embed_model.embed(texts))

        data = [
            Embedding(
                embedding=vec.tolist(),
                index=idx,
                object='embedding'
            )
            for idx, vec in enumerate(vectors)
        ]

        return EmbeddingResponse(
            data=data,
            model=model,
            object='list',
            usage=Usage(prompt_tokens=0, total_tokens=0)
        )

fastembed_handler = FastEmbedProvider()
litellm.custom_provider_map = [
    { 'provider': 'fastembed', 'custom_handler': fastembed_handler}
]