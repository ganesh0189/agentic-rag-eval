# Agentic RAG with Evaluation — Project Context for Claude Code

## What this project is

A LangGraph-based agentic RAG system over Paul Graham's essay corpus (~200 essays),
benchmarking three chunking strategies (fixed-size, recursive, semantic) using RAGAS.

This is a portfolio project for a developer learning RAG evaluation in depth.
The code here is meant to be understood line-by-line by the author, not just shipped.

## How to help me

**My learning goals matter more than speed.** I want to understand every line in
this repo well enough to explain it in an interview.

When I ask for help:
- **Explain before you write.** A short "here's what this code will do and why"
  before any code block helps me a lot.
- **Prefer small, focused changes.** Don't rewrite a file to fix one function.
- **Point out tradeoffs.** If there are two reasonable ways to do something, tell me
  both and recommend one with a reason.
- **Flag when I'm asking for something that conflicts with the project's scope.**
  (See "Out of scope" below.) Push back instead of just building it.

## Things I should write myself (do NOT generate these for me)

- **Eval set questions** (`data/eval_set.json`) — I write the 30 Q&A pairs by hand
  after reading essays. This is where I learn what "good retrieval" means.
- **"Key findings" analysis in the README** — 3–4 paragraphs interpreting the RAGAS
  results. My voice must be visible here. You can help me refine wording, but
  the thinking is mine.
- **The scraper** (`src/rag_eval/scrape_essays.py`) — Milestone 1 warmup.
  Don't generate this unless I explicitly ask. Review only.

## Things you can help me build

- Project scaffolding (pyproject.toml, directory structure, .gitignore)
- `chunkers.py` — draft with me, we pair on tradeoffs
- `indexer.py` — routine FAISS integration
- LangGraph agent structure in `agent.py` — suggest node design, I wire it up
- RAGAS setup in `eval.py` — reference library usage
- Pydantic schemas
- Bug fixes and code review

## Tech stack (locked — do not substitute)

- Python 3.11+, uv for packaging
- LangGraph + LangChain for orchestration
- OpenAI `text-embedding-3-small` for embeddings
- Anthropic Claude Sonnet for LLM calls (router, grader, generator)
- FAISS in-memory for vector store
- RAGAS for evaluation
- Jupyter notebook (via VS Code) for eval results

## Corpus

Paul Graham essays from https://paulgraham.com/articles.html.
Scraped to `data/raw/{slug}.txt`. Gitignored.

## Chunking strategies being compared

1. **Fixed-size** — 500 tokens, no overlap (baseline)
2. **Recursive** — LangChain RecursiveCharacterTextSplitter, 100-token overlap
3. **Semantic** — LangChain SemanticChunker

All three must expose the same function signature so they're swappable.

## The agent (LangGraph)

4 nodes: Router → Retriever → Grader → Generator
With retry loop: Grader → Retriever (max 2 retries).
Structured outputs via Pydantic at Router and Grader nodes.

## Evaluation

- 30 hand-written Q&A pairs in `data/eval_set.json`
- RAGAS metrics: faithfulness, answer relevance, context precision, context recall
- Run agent once per chunking strategy on the eval set
- Publish results table in README with honest written analysis

## Out of scope — if I ask for these, push back

- ❌ Web UI / frontend
- ❌ Database (use file system + in-memory FAISS)
- ❌ Authentication / multi-user
- ❌ Deployment / Docker / cloud
- ❌ Hybrid search (BM25 + vector) — not in v1
- ❌ Re-ranking — not in v1
- ❌ Fine-tuning anything
- ❌ Additional chunking strategies beyond the 3 listed
- ❌ Additional LLM providers beyond Anthropic + OpenAI embeddings

If I ask for any of the above, remind me of this list and ask if I really want
to expand scope or if I should ship v1 first.

## Milestones and current status

- [x] M1 — Scrape PG essays to `data/raw/` (229 essays)
- [ ] M2 — Three chunkers with shared interface (~1.5 hrs)
- [ ] M3 — Indexer builds & caches FAISS indexes (~1 hr)
- [ ] M4 — Write 30 eval Q&A pairs by hand (~3–4 hrs)
- [ ] M5 — LangGraph agent: Router → Retriever → Grader → Generator (~4 hrs)
- [ ] M6 — RAGAS eval, notebook analysis, README writeup (~3–4 hrs)

Update this checklist as milestones finish.

## Repo structure (intended)