"""Evidence extraction for generated samples (US39). The LLM is always stubbed."""
import json
from pathlib import Path

import pytest

from evidence import (
    build_prompt,
    corpus_chunks,
    extract_evidence,
    parse_quotes,
    strip_hop_markers,
    valid_quotes,
)
from validation import validate

ROOT = Path(__file__).resolve().parents[1]

CORPUS = """# Handbook

## 1. Leave

Everyone gets 28 days of annual leave.

After five years you may take a sabbatical of 4 to 12 weeks, unpaid.

## 2. Expenses

Meals are capped at 40 EUR per day.
"""


class StubLLM:
    """Returns the queued replies in order and records every prompt."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.replies.pop(0)


def reply(*quotes: str) -> str:
    return json.dumps(list(quotes))


def extract(llm, kind='single', contexts=None, corpus=CORPUS, **kwargs):
    return extract_evidence(
        question='How much annual leave?',
        answer='28 days.',
        reference_contexts=contexts or ['<1-hop>\n\n## 1. Leave\n\nEveryone gets 28 days of annual leave.'],
        kind=kind,
        corpus_text=corpus,
        complete=llm,
        **kwargs,
    )


def test_strip_hop_markers():
    assert strip_hop_markers('<1-hop>\n\n## 1. Leave\n\ntext') == '## 1. Leave\n\ntext'
    assert strip_hop_markers('plain text') == 'plain text'


def test_prompt_carries_question_answer_and_unmarked_contexts():
    prompt = build_prompt('Q?', 'A.', ['<2-hop>\n\nsome context'])
    assert 'Q?' in prompt and 'A.' in prompt and 'some context' in prompt
    assert '<2-hop>' not in prompt


@pytest.mark.parametrize('text, expected', [
    ('["a", "b"]', ['a', 'b']),
    ('Here you go:\n```json\n["a"]\n```', ['a']),
    ('{"quote": "a"}', []),
    ('not json', []),
    ('["a", 3, ""]', ['a']),
])
def test_parse_quotes(text, expected):
    assert parse_quotes(text) == expected


def test_exact_quote_is_kept():
    assert extract(StubLLM(reply('28 days of annual leave'))) == ['28 days of annual leave']


def test_paraphrased_quote_is_dropped():
    llm = StubLLM(reply('28 days of annual leave', 'twenty-eight days of leave'))
    assert extract(llm) == ['28 days of annual leave']


def test_quote_must_fit_in_one_hybrid_chunk():
    # Two 400-char paragraphs end up in separate 500-char chunks; a quote spanning the
    # boundary is a corpus substring but no single chunk can ever hold it.
    first, second = 'a' * 399 + '.', 'b' * 399 + '.'
    corpus = f'## 1. Long\n\n{first}\n{second}\n'
    spanning = f'{first[-20:]}\n{second[:20]}'
    assert spanning in corpus
    assert not any(spanning in chunk for chunk in corpus_chunks(corpus))
    assert valid_quotes([spanning, first[:30]], corpus) == [first[:30]]


def test_duplicate_quotes_are_kept_once():
    assert extract(StubLLM(reply('28 days', '28 days'))) == ['28 days']


def test_retries_until_valid_evidence():
    llm = StubLLM(reply('a paraphrase'), 'garbage', reply('28 days of annual leave'))
    assert extract(llm, max_attempts=3) == ['28 days of annual leave']
    assert len(llm.prompts) == 3


def test_gives_up_after_max_attempts():
    llm = StubLLM(reply('nope'), reply('still nope'))
    assert extract(llm, max_attempts=2) is None
    assert len(llm.prompts) == 2


def test_multi_needs_two_sections():
    one_section = reply('28 days of annual leave', 'sabbatical of 4 to 12 weeks')
    two_sections = reply('28 days of annual leave', 'capped at 40 EUR per day')
    llm = StubLLM(one_section, two_sections)
    assert extract(llm, kind='multi') == ['28 days of annual leave', 'capped at 40 EUR per day']
    assert len(llm.prompts) == 2


def test_multi_with_one_section_is_dropped():
    llm = StubLLM(reply('28 days of annual leave'), reply('28 days of annual leave'))
    assert extract(llm, kind='multi', max_attempts=2) is None


def test_negative_needs_no_llm():
    llm = StubLLM()
    assert extract(llm, kind='negative') == []
    assert llm.prompts == []


def test_llm_error_counts_as_failed_attempt():
    def flaky(prompt):
        flaky.calls += 1
        if flaky.calls == 1:
            raise RuntimeError('boom')
        return reply('28 days')
    flaky.calls = 0
    assert extract(flaky) == ['28 days']


def test_generate_testset_never_writes_empty_evidence(monkeypatch):
    import generate_testset

    rows = [
        {'user_input': 'Q1', 'reference': 'A1', 'synthesizer_name': 'single_hop_specific',
         'reference_contexts': ['<1-hop>\n\nEveryone gets 28 days of annual leave.']},
        {'user_input': 'Q2', 'reference': 'A2', 'synthesizer_name': 'single_hop_specific',
         'reference_contexts': ['nothing quotable']},
        {'user_input': 'Q3', 'reference': 'A3', 'synthesizer_name': 'multi_hop_specific',
         'reference_contexts': ['<1-hop>\n\nleave', '<2-hop>\n\nexpenses']},
    ]
    llm = StubLLM(
        reply('28 days of annual leave'),
        reply('invented'), reply('invented'), reply('invented'),
        reply('28 days of annual leave', 'capped at 40 EUR per day'),
    )
    samples = generate_testset.build_samples(rows, CORPUS, complete=llm, max_attempts=3)

    assert [s['id'] for s in samples] == ['gen-01', 'gen-02']
    assert [s['input'] for s in samples] == ['Q1', 'Q3']
    assert all(s['metadata']['evidence'] for s in samples)
    assert samples[1]['metadata']['kind'] == 'multi'
    assert samples[0]['metadata']['source'] == 'ragas'
    assert validate(samples, CORPUS) == []


def test_committed_generated_evidence_passes_the_helper_check():
    """The backfilled dataset already meets the rules the helper enforces."""
    corpus = (ROOT / 'corpus' / 'handbook.md').read_text()
    with open(ROOT / 'evals' / 'data' / 'generated_qa.jsonl') as f:
        samples = [json.loads(line) for line in f if line.strip()]
    for s in samples:
        evidence = s['metadata']['evidence']
        assert valid_quotes(evidence, corpus) == evidence, s['id']
