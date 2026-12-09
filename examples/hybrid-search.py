from anthropic import Anthropic
from fastembed import TextEmbedding, SparseTextEmbedding
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams, SparseVector, SparseVectorParams, Modifier, Prefetch, Fusion, FusionQuery

load_dotenv()

with open('../corpus/handbook.md') as file:
    text = file.read()

chunk_size = 500
overlap = 100

dense_model = TextEmbedding()
sparse_model = SparseTextEmbedding('Qdrant/bm25')

points = []



for i in range(0, len(text), chunk_size-overlap):
    chunk = text[i:i+chunk_size]

    dense_vector = list(dense_model.embed([chunk]))[0]
    sparse_vector = list(sparse_model.embed([chunk]))[0]

    point = PointStruct(
        id=len(points),
        vector={'dense': dense_vector.tolist(), 'sparse': SparseVector(**sparse_vector.as_object())},
        payload={'text': chunk}
    )

    points.append(point)

qdrant = QdrantClient(':memory:')
qdrant.create_collection(
    collection_name='handbook',
    vectors_config={'dense': VectorParams(size=384, distance=Distance.COSINE)},
    sparse_vectors_config={'sparse': SparseVectorParams(modifier=Modifier.IDF)}
)
qdrant.upsert(collection_name='handbook', points=points)

question = 'Who is the site lead at 4 Whitehall Quay?'
dense_query = list(dense_model.embed([question]))[0]
sparse_query = list(sparse_model.query_embed([question]))[0]

dense_results = qdrant.query_points(
    collection_name='handbook',
    query=dense_query.tolist(),
    using='dense',
    limit=1
)

hybrid_results = qdrant.query_points(
    collection_name='handbook',
    prefetch=[
        Prefetch(query=dense_query.tolist(), using='dense', limit=10),
        Prefetch(query=SparseVector(**sparse_query.as_object()), using='sparse', limit=10),
    ],
    query=FusionQuery(fusion=Fusion.RRF),
    limit=1
)

client = Anthropic()

for results in [dense_results, hybrid_results]:
    context = results.points[0].payload['text']

    response = client.messages.create(
        model='claude-haiku-5-5',
        max_tokens=16000,
        messages=[{'role': 'user', 'content': f'Context: {context}\n\nQuestion: {question}'}]
    )

    print('Question: ', question)
    print('\nAnswer:\n')
    print(response.content[-1].text)
    print('Context was: ', context)
    print('\n\n\n')