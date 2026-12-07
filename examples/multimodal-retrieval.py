import base64
import numpy as np
from anthropic import Anthropic
from dotenv import load_dotenv
from fastembed import TextEmbedding, ImageEmbedding
from pathlib import Path

load_dotenv()

image_paths = sorted(Path('../images').glob('*.png'))

image_model = ImageEmbedding('Qdrant/clip-ViT-B-32-vision')
text_model = TextEmbedding('Qdrant/clip-ViT-B-32-text')

image_vectors = np.array(list(image_model.embed(image_paths)))

question = 'Which office opened most recently?'
query_vector = list(text_model.embed([question]))[0]

best_match = image_paths[np.argmax(image_vectors @ query_vector)]

with open(best_match, 'rb') as f:
    image_data = base64.standard_b64encode(f.read()).decode('utf-8')

client = Anthropic()

response = client.messages.create(
    model='claude-haiku-5-5',
    max_tokens=16000,
    messages=[{
        'role': 'user',
        'content': [
            {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': image_data}},
            {'type': 'text', 'text': question}
        ]
    }]
)

print(response.content[-1].text)
print('Image was:', best_match)