import numpy as np
from anthropic import Anthropic
from fastembed import TextEmbedding
from dotenv import load_dotenv

load_dotenv()

docs = [
    'My dog is called Max.',
    'My favourite colour is blue.',
    'I live in Paris.'
]

embedding_model = TextEmbedding()
doc_vectors = np.array(list(embedding_model.embed(docs)))

question = 'What is my dog called?'
query_vector = list(embedding_model.embed([question]))[0]

best_match = docs[np.argmax(doc_vectors @ query_vector)]

client = Anthropic()

response = client.messages.create(
    model='claude-haiku-5-5',
    max_tokens=16000,
    messages=[{'role':'user', 'content': f'Context: {best_match}\n\nQuestion: {question}'}]
)

print(response.content[-1].text)