# Highly Configurable, Evaluated RAG Agent (rag-agent.py)

In this repo is a RAG agent, drawing on the examples I have written out in the Advanced RAG Strategies below. It supports multiple chunking and retrieval strategies, as well as semantic enrichment, query transformation and reranking, all through a single configurable interface.

## Quick start

Requirements: Python 3.14+, [uv](https://docs.astral.sh/uv/), Docker and an Anthropic API key.

Install the dependencies:

```bash
uv sync
```

Start the local embedding and reranking server (Infinity, port 7997):

```bash
docker compose up -d models
```

Add your API key to a `.env` file in the repo root:

```bash
echo "ANTHROPIC_API_KEY=your-key" > .env
```

### Run the agent

Ask questions about `corpus/handbook.md` in an interactive loop. The retrieval setup is the `Strategy` at the top of `rag-agent.py`.

```bash
uv run python rag-agent.py
```

### Run the eval suite

Run every strategy against both datasets:

```bash
cd evals && uv run python compare.py
```

Print each metric's mean ± stderr per strategy (the latest run by default):

```bash
cd evals && uv run python report.py
```

Run one strategy:

```bash
cd evals && uv run inspect eval rag_eval.py -T strategy=hybrid-rerank -T dataset=handbook_qa --model anthropic/claude-sonnet-5-5
```

Browse the per-sample logs (scores, retrieved chunks, judge explanations):

```bash
cd evals && uv run inspect view --log-dir logs
```

See [Evals](#evals-evals) for what each metric measures and how to read the results.

## Stack 

I've used LiteLLM to interface with the various models for embeddings, reranking and generation. I've also pulled in Inspect AI as the eval runner, and RAGAS as the metric scorer. 

## Evals (evals/)

A RAG agent can give a wrong answer for two different reasons: the wrong chunks were retrieved, or the model answered badly even though the right context was there. One accuracy score can't tell these apart, so the suite scores every strategy against the same dataset on five metrics, three for retrieval and two for generation.

Inspect AI runs the suite. Evidence Hit is a deterministic scorer; the other four are LLM-as-a-judge metrics from RAGAS.

### Architecture

```mermaid
flowchart TB
    DOC["corpus/handbook.md"]
    DS["Eval dataset<br/>handbook_qa.jsonl + generated_qa.jsonl"]

    subgraph ING["Ingestion · rag/ingester.py · cached per strategy"]
        CH["Chunk<br/>fixed / recursive"] --> EN["Enrich chunks<br/>(optional, Claude)"] --> EMB["Embed<br/>bge-small via Infinity"] --> IDX[("Vector + BM25<br/>indexes")]
    end

    subgraph TASK["Inspect AI task · rag_eval.py · one per strategy × dataset"]
        Q["Question"] --> QT["Transform query<br/>(optional, Claude)"] --> RANK["Retrieve<br/>dense / BM25 / hybrid RRF"] --> RR["Rerank<br/>(optional, ms-marco via Infinity)"] --> CTX["Top k chunks"] --> GEN["Generate answer<br/>Claude"]
    end

    subgraph SC["Scorers · scorers.py · LLM-judge metrics via RAGAS + Claude"]
        subgraph RETM["Retrieval"]
            EH["Evidence Hit<br/>(deterministic)"]
            CR["Context Recall"]
            CP["Context Precision"]
        end
        subgraph GENM["Generation"]
            FA["Faithfulness"]
            FC["Factual Correctness"]
        end
    end

    DOC --> CH
    IDX --> RANK
    DS --> Q
    CTX --> RETM
    CTX --> FA
    GEN --> FA
    GEN --> FC
    DS -. "reference answer, evidence" .-> SC
    SC --> REP["compare.py → logs → report.py<br/>mean ± stderr per strategy"]
```

### Retrieval: was the right context passed to the model?

| Metric | How it's scored |
|---|---|
| **Evidence Hit** | Deterministic. The fraction of a sample's evidence quotes that appear word for word in at least one retrieved chunk. |
| **Context Recall** | LLM judge. The fraction of claims in the reference answer that the retrieved chunks support. Like Evidence Hit, but it allows for paraphrasing. |
| **Context Precision** | LLM judge. Marks each retrieved chunk as relevant or irrelevant to the reference answer, then scores whether the relevant chunks are ranked above the irrelevant ones. |

### Generation: is the answer grounded and correct?

| Metric | How it's scored |
|---|---|
| **Faithfulness** | LLM judge. The fraction of claims in the generated answer that the retrieved chunks support. |
| **Factual Correctness** | LLM judge. How well the claims in the generated answer match the claims in the reference answer. |

### Reading the results

| Pattern | Diagnosis | Fix |
|---|---|---|
| Low context recall, high faithfulness | The model stuck to its context, but the context was wrong or incomplete. | Fix retrieval: chunking, retriever or top k. |
| High context recall, low faithfulness | The right context was retrieved, but the model went beyond it. | Tighten the prompt or change the model. |
| High context recall, low context precision | Relevant chunks were retrieved but ranked below irrelevant ones. | Add reranking. |
| High context recall and faithfulness, low factual correctness | The answer is grounded but incomplete. | Review the retrieved chunks against the reference answer. |

### Dataset (evals/data/)

- `handbook_qa.jsonl`: hand-written samples against `corpus/handbook.md`, each with a reference answer and verbatim evidence quotes. There are three kinds of sample:
  - `single`: a direct question answered by one section of the handbook.
  - `trap`: a question with a false premise ("What salary do I get paid while on sabbatical?"). The correct answer corrects the premise.
  - `negative`: a question the handbook doesn't answer. The reference answer says it isn't covered, so Factual Correctness rewards an answer that declines. The three context metrics and Faithfulness skip these samples, because there is no evidence to retrieve.
- `generated_qa.jsonl`: single-hop and multi-hop samples generated by RAGAS (`evals/generate_testset.py`). They have no evidence quotes, so Evidence Hit skips them.

### Strategies (evals/strategies.py)

| Name | Chunker | Retriever | Reranker |
|---|---|---|---|
| `fixed-dense` | Fixed size (300, 75 overlap) | Dense | – |
| `recursive` | Recursive, structure-aware (500) | Dense | – |
| `hybrid` | Recursive, structure-aware (500) | Hybrid (dense + BM25, RRF) | – |
| `hybrid-rerank` | Recursive, structure-aware (500) | Hybrid (dense + BM25, RRF) | `ms-marco-MiniLM-L-6-v2`, reranking the top 12 candidates |

Every strategy returns the top 3 chunks (`k=3`). To compare a new configuration, add an entry to `STRATEGIES`.

### Running

See [Quick start](#quick-start). To regenerate the synthetic dataset:

```bash
cd evals && uv run python generate_testset.py
```

### Results

<!-- TODO: paste the report.py output for the latest run and add a line or two on what it shows, e.g. the effect of reranking on context precision. -->

## Next
- Give the agent access to a retrieval tool so it can run its own searches.
- Implement metadata filtering to enable querying against subsets of the corpus.
- Grow the hand-written dataset beyond its current 6 samples, especially multi-hop and trap questions.


# Advanced RAG Strategies

I decided to hand-write a number of retrieval strategies I've used in various projects as a way of demonstrating them in their simplest form.

## Fixed Chunk Size (examples/top-k-fixed-chunk-size.py)

Perhaps the simplest implementation, a fixed chunk size with a specified overlap is naively applied to the ingested document. 

This is quick and cheap to build/run. However, a disadvantage is that chunks are often split in the middle of a sentence, table, or code block, leaving a chunk missing surrounded context that aids interpretation.

## Recursive Structure-Aware Chunking (examples/recursive-structure-aware-chunking.py)

A good default chunking method to consider. This chunking strategy recursively breaks down the document into smaller chunks until each one falls below a specified size limit. It breaks down by section, subsection, paragraph and finally by sentence. 

The advantage of this approach is that chunks are much more likely to hold surrounding context for better interpretation. 

The disadvantage is that structurally non-conformant documents will fall back to paragraph and sentence chunking only, leading to a wider variance in chunk sizing. 

It's also possible for large blocks with no natural separator to exceed the chunk size limit. 

## Semantically Enriched Chunking (examples/semantically-enriched-chunking.py)

With semantic enrichment, each chunk is passed to an LLM along with the wider context it sits within, for enrichment with the wider context. 

The advantage of this method is that the LLM identifies context missing from a chunk and re-enriches it with relevant context. 

The disadvantage of this method is each chunk has additional processing overhead, passing each chunk to an LLM adds latency and compute burden at the time of ingestion. 

## Contextual Reranking (examples/contextual-reranking.py)

Contextual reranking takes the top k chunks retrieved for a given request and rescores each chunk against the query with a reranker. A cross-encoder model that reads the query and the chunk at together to produce a single relevance score.

The reranker is then able to discern between the chunks that are simply related to the query, and those that actually answer the question.  

The disadvantage is the addition of both latency and compute overhead to every query.

A risk here is that the reranker cannot surface a better chunk never returned in the original retrieval. This highlights that top k should be set in the 10-20 range as smaller candidate sets can easily drop valuable chunks.

## Query Transformation (examples/query-transformation.py)

Query transformation is the method of modifying a query before embedding it in order to enrich it with context for more precise retrieval.

The benefit of this is most clear with ambiguous queries such as 'How much is the allowance?'. When relevant context around the allowance is buried in the chat history, enriching the embedding query to 'How much is the on-call allowance for a firmware engineer?' means a more targeted comparison against the corpus.

The disadvantage of this method is the increased latency and compute of an additional LLM call in order to enrich the query with the context. An additional risk here is an imprecise enrichment of the query causing drift. 

## Metadata Filtering (examples/metadata-filtering.py)

By storing the chunk along with its associated metadata, we can apply deterministic filtering to the chunk retrieval process. The candidate set is filtered before a semantic search ever occurs. 

This enforces scope and improves precision for well-labelled corpuses. Useful when we know ahead of time that relevant context for a query exists within a specific subset of the corpus. 

The risk is that overly narrow filters or incorrectly categorised chunks can exclude similar chunks, meaning similar chunks outside the filtered set can never be returned. 

## Hybrid Search (examples/hybrid-search.py)

Hybrid search combines two different search lanes, dense vector search, and sparse keyword search (commonly BM25). Then running results through Reciprocal Rank Fusion (RRF) which considers the rank position of a chunk in each lane, surfacing chunks that performed well across both lanes.  

This brings the advantage being able to return both semantically similar results, whilst also surfacing results containing valuable keywords. 

## Agentic RAG (examples/agentic-rag.py)

Agentic RAG is the method of giving the agent access to a search tool rather than running the search deterministically and context stuffing the request ahead of time. 

The benefit is two-fold, it enables search to be called multiple times instead of once. It also allows the LLM to use its judgment to decide relevant search queries, honing future search queries based on the results of previous ones.

The disadvantages here are the increased latency and compute burden. An important risk mitigation is placing a cap on the number of times the model can call the search tool, this limits the downside, and prevents runaway compute in cases where the model gets stuck in a loop. 

## Multimodal RAG (examples/multimodal-retrieval.py)

Multimodal RAG is the method of ingesting multiple file types into the retrieval corpus, eg: text, images, video. Each file modality is embedded into a shared vector space, either with a single multi-modal embeddings model, or a family of aligned models.

A risk here is that a text query against a multimodal corpus can often match text chunks as being much more similar than image data with high similarity. Running a search of each file modality separately can mitigate this scoring discrepancy.