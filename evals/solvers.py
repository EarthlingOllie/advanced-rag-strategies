import asyncio
from inspect_ai.solver import solver, Solver, TaskState, Generate
from rag import Strategy, Retriever


@solver
def retrieve_context(strategy: Strategy) -> Solver:
    with open('handbook.md') as file_handle:
        document = file_handle.read()

    retriever = Retriever(document, strategy)

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        chunks = await asyncio.to_thread(retriever.retrieve, state.input_text)
        return state

    return solve