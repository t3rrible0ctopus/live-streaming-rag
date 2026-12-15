# Streaming Live RAG

Personal project: a RAG pipeline for spoken-style, multi-part, evolving requests.
Dataset: IBM MTRAG benchmark, FiQA (finance) domain only.

## Pipeline (target)
intent gate -> query decomposition -> multi-query retrieval (dense + BM25)
-> RRF fusion -> rerank -> grounded streaming answer -> session-scoped refinement

## Layout
- `src/slrag/ingest/` load MTRAG FiQA data, build the index
- `src/slrag/retrieval/` dense, BM25, RRF fusion (done), rerank
- `src/slrag/pipeline/` gate, decompose, answer, baseline, session memory, streaming simulator
- `src/slrag/eval/` recall@k (done), TTFT, cost, groundedness; `run_eval.py`
- `tests/` unit tests for fusion, metrics, streaming simulator

## Milestones
1. Loader + index for FiQA
2. Baseline (latest turn only) with all four metrics logged
3. Add decomposition + multi-query retrieval + RRF
4. Add intent gate
5. Add reranking
6. Streaming: retrieve on partial transcripts, refine instead of restart
7. Write-up with metric table per variant

## Dev
    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    pytest

## Open decisions
- Embedding model, vector store, LLM provider
- Groundedness scoring method
