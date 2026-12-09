import numpy as np
from anthropic import Anthropic
from fastembed import TextEmbedding
from dotenv import load_dotenv

load_dotenv()

with open('../corpus/handbook.md') as file:
    text = file.read()

sections = text.split('\n## ')

client = Anthropic()

chunk_size = 250
overlap = 50

chunks = []
enriched_chunks = []

for section in sections:
    for i in range(0, len(section), chunk_size - overlap):
        chunk = section[i:i + chunk_size]

        prompt = f'Section: {section}\n\nChunk: {chunk}\n\nWrite one or two sentences that situate this chunk within the section, to improve search retrieval. Answer only with these sentences.'

        response = client.messages.create(
            model='claude-haiku-5-5',
            max_tokens=16000,
            messages=[{'role':'user', 'content': prompt}],
        )

        chunks.append(chunk)
        enriched_chunks.append(response.content[-1].text + '\n\n' + chunk)

embedding_model = TextEmbedding()

question = 'How often can a firmware engineer be on call?'
query_vector = list(embedding_model.embed([question]))[0]

for candidates in (chunks, enriched_chunks):
    chunk_vectors = np.array(list(embedding_model.embed(candidates)))
    context = candidates[np.argmax(chunk_vectors @ query_vector)]

    response = client.messages.create(
        model='claude-haiku-5-5',
        max_tokens=16000,
        messages=[{'role':'user', 'content': f'Context: {context}\n\nQuestion: {question}'}]
    )

    print(response.content[-1].text)
    print('Context was: ', context)
    print('\n\n\n')