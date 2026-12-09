import numpy as np
from anthropic import Anthropic
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from dotenv import load_dotenv

load_dotenv()

with open('../corpus/handbook.md') as file:
    text = file.read()

chunk_size = 300
overlap = 75

chunks = []

for i in range(0, len(text), chunk_size-overlap):
    chunks.append(text[i:i+chunk_size])

embedding_model = TextEmbedding()
chunk_vectors = np.array(list(embedding_model.embed(chunks)))

question = 'How fast must we first reply to a customer who can\'t operate?'
query_vector = list(embedding_model.embed([question]))[0]

top_k = 10

scores = chunk_vectors @ query_vector
top_indices = np.argsort(scores)[-top_k:]

candidates = [chunks[i] for i in reversed(top_indices)]

reranker = TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')
rerank_scores = list(reranker.rerank(question, candidates))

base_best = candidates[0]
reranked_best = candidates[np.argmax(rerank_scores)]

client = Anthropic()

for context in (base_best, reranked_best):
    response = client.messages.create(
        model='claude-haiku-5-5',
        max_tokens=16000,
        messages=[{'role':'user', 'content': f'Context: {context}\n\nQuestion: {question}'}]
    )

    print(response.content[-1].text)
    print('\n')
    print('Context was: ', context)
    print('\n\n\n')