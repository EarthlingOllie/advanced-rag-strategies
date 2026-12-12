"""Dataset validation: a fast precheck that runs before any eval.

Rules:
- every evidence quote is an exact substring of the corpus;
- negative samples carry no evidence;
- other hand-written samples carry evidence (generated samples may not have it yet);
- multi samples quote evidence from at least two corpus sections, where a quote's
  section is the nearest heading before its first occurrence in the corpus;
- each kind has at least `min_per_kind` samples (5 for the hand-written dataset).

Run as a script to check the committed datasets: `uv run python evals/validation.py`.
Exits non-zero and lists every problem if any rule is broken.
"""
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

KINDS = ('single', 'multi', 'trap', 'negative')
GENERATED_SOURCE = 'ragas'

# Minimum samples per kind, by dataset. Generated datasets have no minimum.
MIN_PER_KIND = {'handbook_qa': 5, 'generated_qa': 0}

_HEADING = re.compile(r'^(#{1,6})\s+(.*\S)\s*$')
_FENCE = re.compile(r'^\s*(```|~~~)')


@dataclass(frozen=True)
class Problem:
    sample_id: str | None
    rule: str
    message: str

    def __str__(self) -> str:
        where = f'[{self.sample_id}] ' if self.sample_id is not None else ''
        return f'{where}{self.rule}: {self.message}'


def _sections(corpus_text: str) -> list[tuple[int, str]]:
    """(offset, heading) for each `##`/`###`... heading outside code fences."""
    sections: list[tuple[int, str]] = []
    offset = 0
    in_fence = False
    for line in corpus_text.splitlines(keepends=True):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            match = _HEADING.match(line)
            if match and len(match.group(1)) >= 2:
                sections.append((offset, match.group(2)))
        offset += len(line)
    return sections


def section_of(quote: str, corpus_text: str) -> str | None:
    """Heading of the section holding the quote's first occurrence, or None."""
    position = corpus_text.find(quote)
    if position < 0:
        return None
    current = None
    for offset, heading in _sections(corpus_text):
        if offset > position:
            break
        current = heading
    return current


def validate(samples: list[dict], corpus_text: str, min_per_kind: int = 0) -> list[Problem]:
    problems: list[Problem] = []
    seen: set[str] = set()
    kinds: Counter[str] = Counter()

    for sample in samples:
        sample_id = sample.get('id')
        metadata = sample.get('metadata') or {}
        kind = metadata.get('kind')
        evidence = metadata.get('evidence') or []
        generated = metadata.get('source') == GENERATED_SOURCE

        def problem(rule: str, message: str) -> None:
            problems.append(Problem(sample_id, rule, message))

        if sample_id in seen:
            problem('duplicate_id', 'sample id is used more than once')
        seen.add(sample_id)

        if kind not in KINDS:
            problem('unknown_kind', f'kind {kind!r} is not one of {", ".join(KINDS)}')
        kinds[kind] += 1

        for quote in evidence:
            if quote not in corpus_text:
                problem('evidence_not_in_corpus', f'evidence is not an exact corpus substring: {quote!r}')

        if kind == 'negative':
            if evidence:
                problem('negative_has_evidence', 'negative samples must carry no evidence')
        elif not evidence and not generated:
            problem('missing_evidence', 'non-negative hand-written samples must carry evidence')

        if kind == 'multi' and evidence:
            sections = {section_of(quote, corpus_text) for quote in evidence if quote in corpus_text}
            if len(sections) < 2:
                problem(
                    'multi_single_section',
                    f'multi samples need evidence from at least 2 sections, found {len(sections)}',
                )

    for kind in KINDS:
        if kinds[kind] < min_per_kind:
            problems.append(Problem(
                None,
                'too_few_samples',
                f'{kind}: {kinds[kind]} samples, at least {min_per_kind} required',
            ))

    return problems


def load_samples(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def validate_files(root: Path) -> list[Problem]:
    """Validate every committed dataset against the corpus, as the CI precheck does."""
    corpus_text = (root / 'corpus' / 'handbook.md').read_text()
    problems: list[Problem] = []
    for dataset, minimum in MIN_PER_KIND.items():
        samples = load_samples(root / 'evals' / 'data' / f'{dataset}.jsonl')
        for p in validate(samples, corpus_text, min_per_kind=minimum):
            problems.append(Problem(
                f'{dataset}/{p.sample_id}' if p.sample_id is not None else dataset, p.rule, p.message
            ))
    return problems


def main() -> int:
    problems = validate_files(Path(__file__).resolve().parents[1])
    for p in problems:
        print(p)
    print(f'{len(problems)} dataset problem(s).' if problems else 'Datasets valid.')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
