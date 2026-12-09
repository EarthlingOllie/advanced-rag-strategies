import numpy as np
from anthropic import Anthropic
from fastembed import TextEmbedding
from dotenv import load_dotenv

load_dotenv()

with open('../corpus/handbook.md') as file:
    text = file.read()

chunk_size = 500
overlap = 100

chunks = []

for i in range(0, len(text), chunk_size - overlap):
    chunks.append(text[i:i + chunk_size])

embedding_model = TextEmbedding()
chunk_vectors = np.array(list(embedding_model.embed(chunks)))

def search(query):
    query_vector = list(embedding_model.embed([query]))[0]
    top_indices = np.argsort(chunk_vectors @ query_vector)[-3:]

    return '\n\n'.join([chunks[i] for i in reversed(top_indices)])

tools = [{
    'name': 'search',
    'description': 'Search the Larkspur handbook. Returns the most relevant passages.',
    'input_schema': {
        'type': 'object',
        'properties': { 'query': { 'type': 'string' } },
        'required': ['query']
    }
}]

question = 'When a firmware engineer at L4 is paged at 2am during their rotation. What extra pay do they get?'
messages = [{'role': 'user', 'content': question}]

client = Anthropic()

while True:
    response = client.messages.create(
        model='claude-haiku-5-5',
        max_tokens=16000,
        system='Answer questions about Larkspur using the search tool.',
        tools=tools,
        messages=messages
    )

    if response.stop_reason != 'tool_use':
        break

    messages.append({'role': 'assistant', 'content': response.content})

    tool_results = []

    for block in response.content:
        if block.type == 'tool_use':
            print('Search:', block.input['query'])

            tool_results.append({
                'type': 'tool_result',
                'tool_use_id': block.id,
                'content': search(block.input['query'])
            })

    messages.append({ 'role': 'user', 'content': tool_results })

print(response.content[-1].text)