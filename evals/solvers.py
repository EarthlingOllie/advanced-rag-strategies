import asyncio
from pathlib import Path

from inspect_ai.solver import solver, Solver, TaskState, Generate
from rag import Strategy, Retriever

HANDBOOK = Path(__file__).resolve().parent.parent / 'corpus' / 'handbook.md'
CHUNK_SEPARATOR = '\n\n---\n\n'
PROMPT_TEMPLATE = '<context>\n{context}</context>\n\nQuestion: {question}'


@solver
def retrieve_context(strategy: Strategy) -> Solver:
    with open(HANDBOOK) as file_handle:
        document = file_handle.read()

    retriever = Retriever(document, strategy)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        question = state.input_text
        chunks = await asyncio.to_thread(retriever.retrieve, state.input_text)
        state.metadata['chunks'] = chunks
        state.user_prompt.text = PROMPT_TEMPLATE.format(
            context=CHUNK_SEPARATOR.join(chunks),
            question=question
        )
        return state

    return solve