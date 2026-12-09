from dotenv import load_dotenv
from litellm import completion
from rag import Strategy, Retriever, ChunkerEnum, RetrieverEnum

load_dotenv()

with open('handbook.md') as file_handle:
    document = file_handle.read()

strategy = Strategy(
    chunker=ChunkerEnum.RECURSIVE_STRUCTURALLY_AWARE,
    size=500,
    overlap=100,
    retriever=RetrieverEnum.HYBRID,
    enrich_chunks=False,
    query_transform=None,
    reranker_model=None,
    k=5
)

retriever = Retriever(document, strategy)

def ask(question: str) -> str:

    context = '\n\n---\n\n'.join(retriever.retrieve(question))

    response = completion(
        model='claude-haiku-5-5',
        max_tokens=1024,
        messages=[{
            'role': 'system',
            'content': f'<context>{question}</context>\n\nQuestion: {question}',
        }]
    )

    return response.choices[0].message.content


print(ask('How many days of annual leave do I get?'))