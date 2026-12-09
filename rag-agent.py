from dotenv import load_dotenv
from rag import Strategy, Retriever, ChunkerEnum, RetrieverEnum, model_router


load_dotenv()

with open('corpus/handbook.md') as file_handle:
    document = file_handle.read()

strategy = Strategy(
    chunker=ChunkerEnum.RECURSIVE_STRUCTURALLY_AWARE,
    size=500,
    overlap=100,
    retriever=RetrieverEnum.HYBRID,
    enrich_chunks=False,
    query_transform=None,
    reranker_model='infinity/cross-encoder/ms-marco-MiniLM-L-6-v2',
    k=5
)

retriever = Retriever(document, strategy)

def ask(question: str) -> str:

    context = '\n\n---\n\n'.join(retriever.retrieve(question))

    response = model_router.completion(
        model='claude-haiku-5-5',
        max_tokens=1024,
        messages=[{
            'role': 'system',
            'content': f'<context>{context}</context>',
        }, {
            'role': 'user',
            'content': f'Question: {question}'
        }]
    )

    return response.choices[0].message.content

while True:
    print(ask(input('Enter message: ')))
