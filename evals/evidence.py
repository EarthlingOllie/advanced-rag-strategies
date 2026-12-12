"""Evidence extraction for generated samples (US39).

Asks the pinned judge LLM for minimal verbatim quotes that support a generated sample's answer,
then keeps only quotes the retrieval stage can actually hit:
- the quote is an exact substring of the corpus;
- the quote fits inside a single chunk of the gated (`hybrid`) strategy, so retrieving one
  chunk can contain it.
Multi samples also need quotes from at least two corpus sections. A sample with no valid
evidence is retried, then dropped (`extract_evidence` returns None).

The LLM is passed in as `complete(prompt) -> str`, so tests stub it with no network.
"""
import json
import re
from collections.abc import Callable
from functools import lru_cache

from rag.chunkers import Chunker
from rag.models import JUDGE_MODEL
from strategies import STRATEGIES
from validation import section_of

GATED_STRATEGY = 'hybrid'
MAX_ATTEMPTS = 3

_HOP_MARKER = re.compile(r'^\s*<\d+-hop>\s*')
_JSON_ARRAY = re.compile(r'\[.*\]', re.DOTALL)

PROMPT = """You are tagging evidence for a retrieval evaluation dataset.

Question:
{question}

Reference answer:
{answer}

Reference contexts:
{contexts}

Return the minimal verbatim quotes from the reference contexts that support the reference \
answer. Copy each quote character for character: no paraphrasing, no added or removed words, \
no ellipses, no markdown changes. Keep each quote short (one sentence or less) and inside a \
single paragraph.{multi}

Reply with only a JSON array of strings."""

_MULTI_HINT = ' The answer combines several contexts: quote from at least two of them.'


def strip_hop_markers(context: str) -> str:
    """Remove RAGAS's leading `<n-hop>` marker from a multi-hop reference context."""
    return _HOP_MARKER.sub('', context, count=1)


def build_prompt(question: str, answer: str, reference_contexts: list[str], kind: str = 'single') -> str:
    contexts = '\n\n---\n\n'.join(strip_hop_markers(c) for c in reference_contexts)
    return PROMPT.format(
        question=question, answer=answer, contexts=contexts,
        multi=_MULTI_HINT if kind == 'multi' else '',
    )


def parse_quotes(text: str) -> list[str]:
    """The non-empty strings of the first JSON array in the reply, or [] if there is none."""
    match = _JSON_ARRAY.search(text)
    if not match:
        return []
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]


@lru_cache(maxsize=4)
def corpus_chunks(corpus_text: str) -> tuple[str, ...]:
    """The corpus chunked as the gated strategy chunks it."""
    return tuple(Chunker().chunk(corpus_text, STRATEGIES[GATED_STRATEGY]))


def valid_quotes(quotes: list[str], corpus_text: str) -> list[str]:
    """Quotes that are exact corpus substrings and fit in one gated-strategy chunk, deduplicated."""
    chunks = corpus_chunks(corpus_text)
    kept: list[str] = []
    for quote in quotes:
        if quote in kept or quote not in corpus_text:
            continue
        if any(quote in chunk for chunk in chunks):
            kept.append(quote)
    return kept


def _enough(quotes: list[str], kind: str, corpus_text: str) -> bool:
    if not quotes:
        return False
    if kind == 'multi':
        return len({section_of(q, corpus_text) for q in quotes}) >= 2
    return True


def extract_evidence(
    question: str,
    answer: str,
    reference_contexts: list[str],
    kind: str,
    corpus_text: str,
    complete: Callable[[str], str],
    max_attempts: int = MAX_ATTEMPTS,
) -> list[str] | None:
    """Valid evidence quotes for one sample, [] for negatives, or None to drop the sample."""
    if kind == 'negative':
        return []
    prompt = build_prompt(question, answer, reference_contexts, kind)
    for _ in range(max_attempts):
        try:
            reply = complete(prompt)
        except Exception:
            continue
        quotes = valid_quotes(parse_quotes(reply), corpus_text)
        if _enough(quotes, kind, corpus_text):
            return quotes
    return None


def router_complete(prompt: str) -> str:
    """Ask the pinned judge model through the router. No sampling parameters are sent."""
    from rag import ROUTER

    response = ROUTER.completion(
        model=JUDGE_MODEL,
        max_tokens=1024,
        messages=[{'role': 'user', 'content': prompt}],
    )
    return response.choices[0].message.content or ''
