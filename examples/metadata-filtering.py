from anthropic import Anthropic
from fastembed import TextEmbedding
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

load_dotenv()

with open('../corpus/handbook.md') as file:
    text = file.read()

chunk_size = 500
overlap = 100

sections = text.split('\n## ')
embedding_model = TextEmbedding()
points = []

for section in sections:
    title = section.split('\n')[0]

    for i in range(0, len(section), chunk_size-overlap):
        chunk = section[i:i+chunk_size]
        vector = list(embedding_model.embed([chunk]))[0]

        point = PointStruct(
            id=len(points),
            vector=vector.tolist(),
            payload={'text': chunk, 'section': title}
        )

        points.append(point)

qdrant = QdrantClient(':memory:')
qdrant.create_collection(
    collection_name='handbook',
    vectors_config=VectorParams(size=384, distance=Distance.COSINE)
)
qdrant.upsert(collection_name='handbook', points=points)

question = 'How much notice do I need to give?'
query_vector = list(embedding_model.embed([question]))[0]

section_filter = Filter(
    must=[FieldCondition(key='section', match=MatchValue(value='11. Contractors'))]
)

filtered_results = qdrant.query_points(
    collection_name='handbook',
    query=query_vector.tolist(),
    query_filter=section_filter,
    limit=1
)

unfiltered_results = qdrant.query_points(
    collection_name='handbook',
    query=query_vector.tolist(),
    limit=1
)

for results in (unfiltered_results, filtered_results):
    context = results.points[0].payload['text']

    client = Anthropic()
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