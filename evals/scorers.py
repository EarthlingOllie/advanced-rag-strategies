from inspect_ai import scorer
from inspect_ai.scorer import Scorer, Target, Score, mean, stderr
from inspect_ai.solver import TaskState


@scorer(metrics=[mean(), stderr()])
def evidence_hit_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:

        if not state.metadata['evidence']:
            return Score.unscored(explanation='No evidence to retrieve, empty sample.')

        evidence_matches: int = 0
        evidence_missing: list[str] = []
        for evidence in state.metadata['evidence']:
            if any(evidence in chunk for chunk in state.metadata['chunks']):
                evidence_matches += 1
            else:
                evidence_missing.append(evidence)

        explanation = f'Found {evidence_matches}/{len(state.metadata['evidence'])}.'
        if evidence_missing:
            explanation += f' Missing Evidence: {', '.join(evidence_missing)}'

        return Score(value=evidence_matches / len(state.metadata['evidence']), explanation=explanation, metadata={})
    return score