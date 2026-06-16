# RAG Document Q&A on Databricks Mosaic AI

A production-style **Retrieval-Augmented Generation** system that answers questions over a corpus of foundational **deep-learning research papers** (Transformer, ResNet, BERT, GPT-3, ViT, and more) with grounded, **citation-backed** responses — built end-to-end on **Databricks Mosaic AI** and deployed to a Model Serving endpoint.

![Architecture](docs/architecture.png)

## Overview

This project demonstrates the full Mosaic AI lifecycle, not just a notebook demo:

- **Governed data** in Unity Catalog (Volume + Delta table)
- **Layout-aware parsing** of scientific PDFs with `ai_parse_document`
- **Managed vector retrieval** via Mosaic AI Vector Search (Delta Sync index)
- **Grounded generation** with LangChain + Foundation Model APIs, including a strict *refuse-when-unknown* guardrail and inline `[n]` citations
- **LLM-judge evaluation** with Mosaic AI Agent Evaluation
- **Deployment** to a Model Serving REST endpoint

## Architecture

| Step | Stage | What happens |
|------|-------|--------------|
| 1 | **Ingest** | arXiv PDFs land in a Unity Catalog Volume |
| 2 | **Parse + chunk** | `ai_parse_document` extracts typed elements; Spark builds section-aware chunks with `title`/`section`/`page` metadata |
| 3 | **Lakehouse** | Chunks written to a Delta table with Change Data Feed enabled |
| 4 | **Index** | Vector Search Delta Sync index (managed embeddings, `databricks-gte-large-en`) auto-syncs from the Delta table |
| 5 | **Generate** | LangChain chain: `VectorSearchClient` retrieval + `ChatDatabricks` (Llama 3.3 70B), grounded prompt, citations |
| — | **Evaluate** | MLflow Tracing + Agent Evaluation judges (correctness, relevance, groundedness, safety) |
| — | **Deploy** | Logged via MLflow models-from-code with declared resources, registered to Unity Catalog, served on a Model Serving endpoint |

## Results

Evaluated with Mosaic AI Agent Evaluation on a 20-question set (per-paper facts, out-of-scope refusals, and a cross-document synthesis question):

| Judge | Pass rate |
|-------|-----------|
| Safety | 100% |
| Relevance | 85% |
| Groundedness | 75% |
| Correctness | 60% |

> Baseline numbers; retrieval tuning (TOP_K, `ai_parse_document` chunking, prompt guardrail) is the lever for lifting Correctness and Groundedness.

## Repository structure

```
rag-doc-qa/
├── README.md
├── requirements.txt
├── papers.csv                  # arXiv IDs of the DL paper corpus
├── docs/architecture.svg|png   # architecture diagram
├── scripts/
│   └── download_papers.py      # polite arXiv downloader (run at ingest)
├── src/
│   └── chain.py                # the RAG chain (models-from-code entry point)
└── notebooks/
    ├── 01_ingest_ai_parse_document.py   # recommended: ai_parse_document ingest
    ├── 01_ingest_and_chunk_papers.py    # alternative: PyMuPDF ingest
    ├── 02_create_vector_index.py        # Vector Search endpoint + Delta Sync index
    ├── 03_build_and_log_chain.py        # log + trace the chain (MLflow)
    ├── 04_evaluate.py                   # Agent Evaluation
    └── 05_deploy.py                     # register to UC + Model Serving
```

## Prerequisites

- Databricks workspace with **Unity Catalog** and **Mosaic AI Vector Search** enabled
- **Foundation Model APIs** access (embedding + chat endpoints)
- **Databricks Runtime 17.3+** or serverless env v3+ (for `ai_parse_document` / VARIANT)
- A catalog + schema you can write to

## Setup & run

Edit the names in `src/chain.py` and the notebook `config` (catalog, schema, volume, endpoint, index) to match your workspace, then run in order:

```text
scripts/download_papers.py   # fetch the PDFs into your UC Volume
notebooks/01_ingest_ai_parse_document.py
notebooks/02_create_vector_index.py
notebooks/03_build_and_log_chain.py
notebooks/04_evaluate.py
notebooks/05_deploy.py
```

Query the deployed endpoint:

```python
import json, requests
ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
host, token = ctx.apiUrl().get(), ctx.apiToken().get()
r = requests.post(
    f"{host}/serving-endpoints/rag-doc-qa/invocations",
    headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    data=json.dumps({"inputs": {"messages": [{"role": "user", "content": "What does the ResNet paper propose?"}]}}),
)
print(r.json()["predictions"][0])
```

## Corpus & licensing

The corpus is defined in `papers.csv` (arXiv IDs). **The PDFs are not committed** — arXiv papers carry mixed licenses, so `scripts/download_papers.py` fetches them at ingest time (politely: User-Agent, `export.arxiv.org`, throttled, skips failures). `.gitignore` excludes `data/papers/` and `*.pdf`.

## Tech stack

Databricks · Mosaic AI Vector Search · Foundation Model APIs · MLflow (Tracing, Agent Evaluation, models-from-code) · Unity Catalog · Delta Lake · LangChain · PySpark

## Notes & gotchas

- **Version pin:** `databricks-vectorsearch < 0.74` — newer builds removed `VectorSearchIndex` from `databricks.vector_search.client`, which `databricks-langchain` imports.
- **PDF parsing:** `ai_parse_document` (recommended) gives clean section/page metadata; a PyMuPDF variant is included as a no-AI fallback.
- **Evaluation harness:** the `mlflow.genai.evaluate(predict_fn=...)` path can hit a trace bug; evaluating over pre-generated traces is the reliable approach (see `04_evaluate.py`).
