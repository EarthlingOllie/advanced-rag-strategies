import numpy as np
from anthropic import Anthropic
from fastembed import TextEmbedding
from dotenv import load_dotenv

load_dotenv()

with open('../corpus/handbook.md') as file:
    text = file.read()

chunk_size = 300
separators = ['\n## ', '\n### ', '\n\n', '. ']

def split(text, separators):
    if len(text) <= chunk_size or not separators:
        return [text]

    chunks = []

    for part in text.split(separators[0]):
        for piece in split(part, separators[1:]):
            if chunks and len(chunks[-1]) + len(piece) <= chunk_size:
                chunks[-1] += separators[0] + piece
            else:
                chunks.append(piece)

    return chunks

chunks = split(text, separators)

embedding_model = TextEmbedding()
chunk_vectors = np.array(list(embedding_model.embed(chunks)))

question = 'How many days of vacation do I get?'
query_vector = list(embedding_model.embed([question]))[0]

context = chunks[np.argmax(chunk_vectors @ query_vector)]

client = Anthropic()

response = client.messages.create(
    model='claude-haiku-5-5',
    max_tokens=16000,
    messages=[{'role':'user', 'content': f'Context: {context}\n\nQuestion: {question}'}]
)

print(response.content[-1].text)

print('Context was: ', context)