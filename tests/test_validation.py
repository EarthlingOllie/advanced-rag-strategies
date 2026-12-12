"""Dataset validation: the fast precheck that runs before any eval (WU1)."""
from pathlib import Path

import pytest

from validation import KINDS, load_samples, section_of, validate, validate_files

ROOT = Path(__file__).resolve().parents[1]

CORPUS = """# Handbook

Intro text before any numbered section.

## 1. Leave

### 1.1 Annual Leave

Everyone gets 28 days of annual leave.

### 1.2 Sabbatical

After five years you may take a sabbatical of 4 to 12 weeks, unpaid.

```bash
# Not a heading
lark deploy --env staging
```

## 2. Expenses

Meals are capped at 40 EUR per day.
"""


def sample(id, kind, evidence, **metadata):
    return {
        'id': id,
        'input': f'question {id}',
        'target': f'answer {id}',
        'metadata': {'kind': kind, 'evidence': evidence, **metadata},
    }


def full_set():
    """A valid dataset with exactly one sample of each kind."""
    return [
        sample('s', 'single', ['Everyone gets 28 days of annual leave.']),
        sample('m', 'multi', ['28 days of annual leave', 'capped at 40 EUR per day']),
        sample('t', 'trap', ['sabbatical of 4 to 12 weeks, unpaid']),
        sample('n', 'negative', []),
    ]


def rules(problems):
    return {(p.sample_id, p.rule) for p in problems}


def test_valid_dataset_has_no_problems():
    assert validate(full_set(), CORPUS, min_per_kind=1) == []


def test_paraphrased_quote_is_rejected():
    samples = full_set()
    samples[0]['metadata']['evidence'] = ['Everybody receives 28 days of annual leave.']
    assert rules(validate(samples, CORPUS)) == {('s', 'evidence_not_in_corpus')}


def test_negative_with_evidence_is_rejected():
    samples = full_set()
    samples[3]['metadata']['evidence'] = ['Everyone gets 28 days of annual leave.']
    assert rules(validate(samples, CORPUS)) == {('n', 'negative_has_evidence')}


def test_multi_with_one_section_is_rejected():
    samples = full_set()
    samples[1]['metadata']['evidence'] = ['Everyone gets 28 days', 'annual leave.']
    assert rules(validate(samples, CORPUS)) == {('m', 'multi_single_section')}


def test_kind_below_minimum_is_rejected():
    problems = validate(full_set(), CORPUS, min_per_kind=2)
    assert rules(problems) == {(None, 'too_few_samples')}
    assert len(problems) == len(KINDS)
    assert all('1' in p.message and '2' in p.message for p in problems)


def test_hand_written_non_negative_without_evidence_is_rejected():
    samples = full_set()
    samples[2]['metadata']['evidence'] = []
    assert rules(validate(samples, CORPUS)) == {('t', 'missing_evidence')}


def test_generated_sample_without_evidence_is_allowed():
    samples = full_set() + [sample('g', 'single', [], source='ragas')]
    assert validate(samples, CORPUS) == []


def test_generated_sample_evidence_is_still_substring_checked():
    samples = full_set() + [sample('g', 'single', ['not in the corpus'], source='ragas')]
    assert rules(validate(samples, CORPUS)) == {('g', 'evidence_not_in_corpus')}


def test_unknown_kind_and_duplicate_id_are_rejected():
    samples = full_set() + [sample('s', 'bogus', ['Meals are capped'])]
    assert rules(validate(samples, CORPUS)) == {('s', 'unknown_kind'), ('s', 'duplicate_id')}


def test_section_is_nearest_preceding_heading_ignoring_code_fences():
    assert section_of('28 days of annual leave', CORPUS) == '1.1 Annual Leave'
    assert section_of('lark deploy --env staging', CORPUS) == '1.2 Sabbatical'
    assert section_of('Meals are capped', CORPUS) == '2. Expenses'
    assert section_of('Intro text', CORPUS) is None
    assert section_of('absent', CORPUS) is None


def test_committed_datasets_have_valid_evidence():
    """Real datasets against the real corpus: substring, per-kind and section rules."""
    corpus = (ROOT / 'corpus' / 'handbook.md').read_text()
    for name in ('handbook_qa', 'generated_qa'):
        samples = load_samples(ROOT / 'evals' / 'data' / f'{name}.jsonl')
        assert validate(samples, corpus) == [], name


def test_committed_datasets_pass_full_precheck():
    """The CI precheck, including the minimum count per kind in handbook_qa (5 each)."""
    problems = validate_files(ROOT)
    if any(p.rule == 'too_few_samples' for p in problems) and len(
        load_samples(ROOT / 'evals' / 'data' / 'handbook_qa.jsonl')
    ) < 4 * 5:
        pytest.xfail('handbook_qa has not been grown to 5 samples per kind yet (WU4)')
    assert problems == []
