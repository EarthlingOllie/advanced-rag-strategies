import numpy as np
from anthropic import Anthropic
from fastembed import TextEmbedding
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

history = [
    {'role': 'user', 'content': 'Does the firmware team have its own on-call rotation?'},
    {'role': 'assistant', 'content': 'Yes, it runs two-week rotations handing over on Mondays at 09:00 CET.'},
]

question = 'How much is the allowance?'

client = Anthropic()


response = client.messages.create(
    model='claude-haiku-5-5',
    max_tokens=16000,
    system='Rewrite the last user message as a standalone question. Answer only with the question.',
    messages=history + [{'role': 'user', 'content': question}]
)

rewritten_question = response.content[-1].text

for query in (question, rewritten_question):
    query_vector = list(embedding_model.embed([query]))[0]
    context = chunks[np.argmax(chunk_vectors @ query_vector)]

    response = client.messages.create(
        model='claude-haiku-5-5',
        max_tokens=16000,
        messages=[{'role':'user', 'content': f'Context: {context}\n\nQuestion: {query}'}]
    )

    print('Question: ', query)
    print('\nAnswer:\n')
    print(response.content[-1].text)
    print('Context was: ', context)
    print('\n\n\n')