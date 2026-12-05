# Advanced RAG Strategies

I decided to hand-write a number of retrieval strategies I've used in various projects as a way of demonstrating them in their simplest form.

## Fixed Chunk Size (top-k-fixed-chunk-size.py)

Perhaps the simplest implementation, a fixed chunk size with a specified overlap is naively applied to the ingested document. 

This is quick and cheap to build/run. However, a disadvantage is that chunks are often split in the middle of a sentence, table, or code block, leaving a chunk missing surrounded context that aids interpretation.

## Recursive Structure-Aware Chunking (recursive-structure-aware-chunking.py)

A good default chunking method to consider. This chunking strategy recursively breaks down the document into smaller chunks until each one falls below a specified size limit. It breaks down by section, subsection, paragraph and finally by sentence. 

The advantage of this approach is that chunks are much more likely to hold surrounding context for better interpretation. 

The disadvantage is that structurally non-conformant documents will fall back to paragraph and sentence chunking only, leading to a wider variance in chunk sizing. 

It's also possible for large blocks with no natural separator to exceed the chunk size limit. 

## Semantically Enriched Chunking

With semantic enrichment, each chunk is passed to an LLM along with the wider context it sits within. 

The advantage of this method is that the LLM identifies context missing from a chunk and re-enriches it with relevant context. 

The disadvantage of this method is each chunk has additional processing overhead, passing it to an LLM, adds a latency and compute burden. 

## Contextual Reranking

Contextual reranking takes the top k chunks retrieved for a given request and rescores each chunk against the query with a reranker. A cross-encoder model that reads the query and the chunk at together to produce a single relevance score.

The reranker is then able to discern between the chunks that are simply related to the query, and those that actually answer the question.  

The disadvantage is the addition of both latency and compute overhead to every query.

A risk here is that the reranker cannot surface a better chunk never returned in the original retrieval. This highlights that top k should be set in the 10-20 range as smaller candidate sets can easily drop valuable chunks.

## Query Transformation



## Metadata Filtering

By storing the chunk along with its associated metadata, we can apply deterministic filtering to the chunk retrieval process. The candidate set is filtered before a semantic search ever occurs. 

This enforces scope and improves precision for well-labelled corpuses. Useful when we know ahead of time that relevant context for a query exists within a specific subset of the corpus. 

The risk is that overly narrow filters or incorrectly categorised chunks can exclude similar chunks, meaning similar chunks outside the filtered set can never be returned. 

## Hybrid Search

Hybrid search combines two different search lanes, dense vector search, and sparse keyword search (commonly BM25). Then running results through Reciprocal Rank Fusion (RRF) which considers the rank position of a chunk in each lane, surfacing chunks that performed well across both lanes.  

This brings the advantage being able to return both semantically similar results, whilst also surfacing results containing valuable keywords. 

## Agentic RAG 

Agentic RAG is the method of giving the agent access to a search tool rather than running the search deterministically and context stuffing the request ahead of time. 

The benefit is two-fold, it enables search to be called multiple times instead of once. It also allows the LLM to use its judgment to decide relevant search queries, honing future search queries based on the results of previous ones.

The ris# Advanced RAG Strategies

I decided to hand-write a number of retrieval strategies I've used in various projects as a way of demonstrating them in their simplest form.

## Fixed Chunk Size (top-k-fixed-chunk-size.py)

Perhaps the simplest implementation, a fixed chunk size with a specified overlap is naively applied to the ingested document. 

This is quick and cheap to build/run. However, a disadvantage is that chunks are often split in the middle of a sentence, table, or code block, leaving a chunk missing surrounded context that aids interpretation.

## Recursive Structure-Aware Chunking (recursive-structure-aware-chunking.py)

A good default chunking method to consider. This chunking strategy recursively breaks down the document into smaller chunks until each one falls below a specified size limit. It breaks down by section, subsection, paragraph and finally by sentence. 

The advantage of this approach is that chunks are much more likely to hold surrounding context for better interpretation. 

The disadvantage is that structurally non-conformant documents will fall back to paragraph and sentence chunking only, leading to a wider variance in chunk sizing. 

It's also possible for large blocks with no natural separator to exceed the chunk size limit. 

## Semantically Enriched Chunking

With semantic enrichment, each chunk is passed to an LLM along with the wider context it sits within. 

The advantage of this method is that the LLM identifies context missing from a chunk and re-enriches it with relevant context. 

The disadvantage of this method is each chunk has additional processing overhead, passing it to an LLM, adds a latency and compute burden. 

## Contextual Reranking

Contextual reranking takes the top k chunks retrieved for a given request and rescores each chunk against the query with a reranker. A cross-encoder model that reads the query and the chunk at together to produce a single relevance score.

The reranker is then able to discern between the chunks that are simply related to the query, and those that actually answer the question.  

The disadvantage is the addition of both latency and compute overhead to every query.

A risk here is that the reranker cannot surface a better chunk never returned in the original retrieval. This highlights that top k should be set in the 10-20 range as smaller candidate sets can easily drop valuable chunks.

## Query Transformation

Query transformation is the method of modifying a query before embedding it in order to enrich it with context for more precise retrieval.  

The benefit of this is most clear with ambiguous queries such as 'How much is the allowance?'. When relevant context around the allowance is buried in the chat history, enriching the embedding query to 'How much is the on-call allowance for a firmware engineer?' means a more targeted comparison against the corpus.

The disadvantage of this method is the increased latency and compute of an additional LLM call in order to enrich the query with the context. An additional risk here is an imprecise enrichment of the query causing drift. 

## Metadata Filtering

By storing the chunk along with its associated metadata, we can apply deterministic filtering to the chunk retrieval process. The candidate set is filtered before a semantic search ever occurs. 

This enforces scope and improves precision for well-labelled corpuses. Useful when we know ahead of time that relevant context for a query exists within a specific subset of the corpus. 

The risk is that overly narrow filters or incorrectly categorised chunks can exclude similar chunks, meaning similar chunks outside the filtered set can never be returned. 

## Hybrid Search

Hybrid search combines two different search lanes, dense vector search, and sparse keyword search (commonly BM25). Then running results through Reciprocal Rank Fusion (RRF) which considers the rank position of a chunk in each lane, surfacing chunks that performed well across both lanes.  

This brings the advantage being able to return both semantically similar results, whilst also surfacing results containing valuable keywords. 

## Agentic RAG 

Agentic RAG is the method of giving the agent access to a search tool rather than running the search deterministically and context stuffing the request ahead of time. 

The benefit is two-fold, it enables search to be called multiple times instead of once. It also allows the LLM to use its judgment to decide relevant search queries, honing future search queries based on the results of previous ones.

The disadvantages here are the increased latency and compute burden. An important risk mitigation is placing a cap on the number of times the model can call the search tool, this limits the downside, and prevents runaway compute in cases where the model gets stuck in a loop. 

## Multimodal RAG

Multimodal RAG is the method of ingesting multiple file types into the retrieval corpus, eg: text, images, video. Each file modality is embedded into a shared vector space, either with a single multi-modal embeddings model, or a family of aligned models.

A risk here is that a text query against a multimodal corpus can often match text chunks as being much more similar than image data with high similarity. Running a search of each file modality separately can mitigate this scoring discrepancy.