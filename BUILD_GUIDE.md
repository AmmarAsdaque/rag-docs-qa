# RAG Document Q&A on Databricks Mosaic AI — Build Guide

A production-style Retrieval-Augmented Generation app over your **private documents**, built entirely on **Databricks Mosaic AI**: Unity Catalog Volumes → Delta chunks table → **Vector Search** (Delta Sync) → **Foundation Model APIs** via `databricks-langchain` → **MLflow** eval + tracing → **Agent Framework** deployment to Model Serving.

Plan + reference only — you build it; pull me in when stuck.

> APIs in this space move fast. Treat snippets as starting points and check the linked docs for the exact current signatures.

---

## 1. What you're building

1. **Land** raw docs (PDF/MD/TXT) in a **Unity Catalog Volume**.
2. **Parse + chunk** them with Spark and write chunks to a **Delta table** (with a primary key, Change Data Feed on).
3. Create a **Vector Search endpoint** + a **Delta Sync index** over that table. Databricks computes & **auto-syncs embeddings** from your chosen embedding model endpoint — no manual re-embedding scripts.
4. **Retrieve + generate**: `DatabricksVectorSearch` retriever + `ChatDatabricks` LLM in an LCEL chain (or an Agent Framework agent with a `VectorSearchRetrieverTool`), producing grounded answers **with citations**.
5. **Evaluate** with **Mosaic AI Agent Evaluation** (`mlflow.evaluate`), trace everything with **MLflow Tracing**.
6. **Deploy** with `databricks.agents.deploy` → a serving endpoint + Review App.

**Why this is a strong portfolio piece:** it demonstrates the full Mosaic AI lifecycle — governed data, managed vector search, foundation models, evaluation, and one-command deployment — not just a local script. It also pairs naturally with your PySpark/Delta project (the chunks table *is* a small data-engineering pipeline).

---

## 2. Architecture

```
 UC Volume (raw docs)
        │  Spark: parse + chunk
        ▼
 Delta table  catalog.schema.docs_chunks      (chunk_id, content, source, page; CDF on)
        │  Delta Sync (managed embeddings: databricks-gte-large-en)
        ▼
 Vector Search Index  catalog.schema.docs_index   ◀── auto-updates as the Delta table changes
        │  similarity / hybrid search (top-k)
        ▼
 Retriever ──▶ grounded Prompt(context+question) ──▶ ChatDatabricks (FM API) ──▶ answer + [citations]
        │
        ├─ MLflow Tracing (every step logged)
        ├─ Agent Evaluation (mlflow.evaluate, model_type="databricks-agent")
        └─ agents.deploy ──▶ Model Serving endpoint + Review App
```

---

## 3. Stack & decisions

| Concern | Choice | Notes |
|---|---|---|
| Integration package | **`databricks-langchain`** | Provides `ChatDatabricks`, `DatabricksEmbeddings`, `DatabricksVectorSearch`, `VectorSearchRetrieverTool`. |
| Vector store | **Mosaic AI Vector Search — Delta Sync index** | Auto-syncs from the Delta table; UC-governed; serverless. |
| Embeddings | Foundation Model endpoint **`databricks-gte-large-en`** (or `databricks-bge-large-en`) | Managed embeddings: the index computes them for you. |
| LLM | **`databricks-meta-llama-3-3-70b-instruct`** (or a Claude endpoint on Mosaic) | Swap via config; pay-per-token FM API. |
| Orchestration | **LangChain LCEL** (or Agent Framework) | LCEL for a simple chain; Agent Framework when you want tools/multi-step. |
| Chunking | `RecursiveCharacterTextSplitter` in a Spark UDF (or `ai_parse_document`) | `chunk_size≈1000`, `overlap≈150`; tune. |
| Tracking / eval | **MLflow** (Tracing + `mlflow.evaluate` agent metrics) | No local pytest fakes here — eval is data-driven on Databricks. |
| Deploy | **`databricks.agents.deploy`** → Model Serving | Gives a REST endpoint + Review App for feedback. |
| Governance | **Unity Catalog** | Catalog/schema for the table, index, and registered model. |

---

## 4. Prerequisites

- A Databricks workspace with **Unity Catalog** enabled and **serverless** (or a cluster with the Vector Search + ML runtime).
- **Mosaic AI Vector Search** enabled; permission to create endpoints.
- **Foundation Model APIs** access (pay-per-token) for the embedding + chat endpoints.
- A catalog + schema you can write to, e.g. `main.rag_demo`.
- Installed in your notebook/cluster: `databricks-langchain`, `databricks-vectorsearch`, `mlflow`, `databricks-agents`, plus `langchain` / `langchain-text-splitters` and `pypdf` for parsing.

```python
%pip install -U databricks-langchain databricks-vectorsearch mlflow databricks-agents langchain langchain-text-splitters pypdf
dbutils.library.restartPython()
```

---

## 5. Project layout

Databricks-friendly: notebooks for the pipeline, a small `src/` for the chain so you can log it with **models-from-code**.

```
rag-doc-qa/
├── README.md
├── config.py                     # catalog/schema/endpoint names (plain module)
├── notebooks/
│   ├── 01_ingest_and_chunk.py    # UC Volume -> Delta chunks table
│   ├── 02_create_vector_index.py # endpoint + delta-sync index
│   ├── 03_build_and_log_chain.py # build chain, log to MLflow, trace
│   ├── 04_evaluate.py            # Agent Evaluation on an eval set
│   └── 05_deploy.py              # agents.deploy -> serving endpoint
├── src/
│   └── chain.py                  # the RAG chain (models-from-code entry)
├── data/
│   └── eval/eval_set.jsonl       # request / expected_response pairs
└── requirements.txt
```

---

## 6. Build order

1. **Config** — names for catalog, schema, volume, table, endpoint, index, models.
2. **Ingest + chunk** (`01`) — load from the Volume, split, write the Delta chunks table (CDF on, primary key).
3. **Index** (`02`) — create the Vector Search endpoint, then the Delta Sync index; wait until it's ONLINE.
4. **Chain** (`src/chain.py` + `03`) — retriever + prompt + `ChatDatabricks`; log with MLflow, enable tracing.
5. **Evaluate** (`04`) — run Agent Evaluation against your eval set; read the metrics.
6. **Deploy** (`05`) — register to UC, `agents.deploy`, test the endpoint + Review App.

---

## 7. Reference snippets

### 7.1 Config — `config.py`

```python
CATALOG = "main"
SCHEMA = "rag_demo"
VOLUME = "docs"                                  # /Volumes/main/rag_demo/docs
CHUNKS_TABLE = f"{CATALOG}.{SCHEMA}.docs_chunks"
VS_ENDPOINT = "rag-demo-endpoint"
VS_INDEX = f"{CATALOG}.{SCHEMA}.docs_index"
EMBEDDING_ENDPOINT = "databricks-gte-large-en"
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
TOP_K = 4
```

### 7.2 Ingest + chunk → Delta — `notebooks/01_ingest_and_chunk.py`

```python
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, StringType
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CATALOG, SCHEMA, VOLUME, CHUNKS_TABLE

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

# 1) read raw text from the Volume (md/txt shown; for PDFs parse with pypdf or ai_parse_document)
raw = (spark.read.format("text").option("wholetext", True)
       .load(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/")
       .withColumn("source", F.col("_metadata.file_name")))

# 2) chunk with a UDF
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

@F.udf(ArrayType(StringType()))
def chunk_text(text):
    return splitter.split_text(text or "")

chunks = (raw
    .withColumn("chunk", F.explode(chunk_text("value")))
    .withColumn("chunk_id", F.expr("uuid()"))      # or a deterministic hash(source, pos)
    .select("chunk_id", F.col("chunk").alias("content"), "source"))

# 3) write Delta table WITH Change Data Feed (required for Delta Sync)
(chunks.write.mode("overwrite")
    .option("delta.enableChangeDataFeed", "true")
    .saveAsTable(CHUNKS_TABLE))

spark.sql(f"ALTER TABLE {CHUNKS_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
```

> **You implement:** PDF parsing (pypdf in a pandas UDF, or `ai_parse_document`), page-number metadata, and **deterministic `chunk_id`** so re-ingest upserts instead of duplicating.

### 7.3 Create endpoint + Delta Sync index — `notebooks/02_create_vector_index.py`

```python
from databricks.vector_search.client import VectorSearchClient
from config import VS_ENDPOINT, VS_INDEX, CHUNKS_TABLE, EMBEDDING_ENDPOINT

vsc = VectorSearchClient()

# create the endpoint (idempotent-ish: wrap in try/except or check existence)
vsc.create_endpoint(name=VS_ENDPOINT, endpoint_type="STANDARD")

# managed-embeddings delta sync index: Databricks embeds `content` for you
index = vsc.create_delta_sync_index(
    endpoint_name=VS_ENDPOINT,
    index_name=VS_INDEX,
    source_table_name=CHUNKS_TABLE,
    pipeline_type="TRIGGERED",                 # or "CONTINUOUS"
    primary_key="chunk_id",
    embedding_source_column="content",
    embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
)
index.wait_until_ready(verbose=True)           # block until ONLINE before querying
```

To refresh after new data (TRIGGERED): `vsc.get_index(VS_ENDPOINT, VS_INDEX).sync()`.

### 7.4 The RAG chain — `src/chain.py` (models-from-code entry point)

```python
import mlflow
from databricks_langchain import ChatDatabricks, DatabricksVectorSearch
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from config import VS_INDEX, LLM_ENDPOINT, TOP_K

vector_store = DatabricksVectorSearch(
    index_name=VS_INDEX,
    columns=["chunk_id", "content", "source"],
)
retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})

def format_context(docs):
    return "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer ONLY from the context. If it's not there, say you don't know. "
     "Cite sources inline as [n] using the numbered blocks."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1)

chain = (
    {"context": retriever | format_context, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

mlflow.models.set_model(chain)        # <-- makes this file loggable as a model
```

### 7.5 Log + trace — `notebooks/03_build_and_log_chain.py`

```python
import mlflow
mlflow.langchain.autolog()            # MLflow Tracing for every invocation

with mlflow.start_run(run_name="rag-chain"):
    logged = mlflow.langchain.log_model(
        lc_model="../src/chain.py",   # models-from-code
        artifact_path="chain",
        pip_requirements=["databricks-langchain", "langchain", "mlflow"],
    )

# quick smoke test
m = mlflow.langchain.load_model(logged.model_uri)
print(m.invoke("What is this project about?"))
```

### 7.6 Agent Evaluation — `notebooks/04_evaluate.py`

```python
import mlflow, pandas as pd

eval_df = pd.read_json("../data/eval/eval_set.jsonl", lines=True)
# columns: "request" (question) and optionally "expected_response"

with mlflow.start_run(run_name="rag-eval"):
    results = mlflow.evaluate(
        model=logged.model_uri,           # from 03
        data=eval_df,
        model_type="databricks-agent",    # Mosaic AI Agent Evaluation judges
    )
print(results.metrics)                    # correctness, groundedness, relevance, etc.
```

`eval_set.jsonl` example rows:

```json
{"request": "What embedding model does the index use?", "expected_response": "databricks-gte-large-en"}
{"request": "Where are the raw documents stored?", "expected_response": "A Unity Catalog Volume"}
```

### 7.7 Deploy — `notebooks/05_deploy.py`

```python
import mlflow
from databricks import agents
from config import CATALOG, SCHEMA

mlflow.set_registry_uri("databricks-uc")
uc_model = f"{CATALOG}.{SCHEMA}.rag_agent"

registered = mlflow.register_model(model_uri=logged.model_uri, name=uc_model)
deployment = agents.deploy(uc_model, registered.version)
print(deployment.query_endpoint)      # REST endpoint; Review App URL also created
```

---

## 8. Governance (Unity Catalog)

Everything lands in one catalog/schema: the **Volume** (raw docs), the **Delta chunks table**, the **Vector Search index**, and the **registered model**. Grant access at the schema level; lineage and access controls come for free. Mention this on the portfolio — governed RAG is a differentiator.

---

## 9. Testing & evaluation approach

On Databricks you don't unit-test with fake models — you **evaluate**:

- **MLflow Tracing** shows the retrieved chunks and the final prompt for each call (debug retrieval quality here).
- **Agent Evaluation** scores correctness, groundedness, and relevance against `eval_set.jsonl`.
- Keep a *small* curated eval set in the repo; expand it as you find failure cases. That eval set is itself a portfolio artifact.

You can still keep one tiny pure-Python unit test for `format_context` (numbering/citation formatting) since it has no Databricks deps.

---

## 10. Stretch goals

- **Hybrid search** (vector + keyword) in the index query for SKU/identifier-heavy corpora.
- **Agent Framework version**: replace the fixed chain with an agent that has a `VectorSearchRetrieverTool` + other tools (calculator, UC function), multi-step.
- **Reranking** over the top-k before prompting.
- **Guardrails** + PII handling on inputs/outputs.
- **CONTINUOUS** sync + scheduled ingest job (ties into your data-engineering project).

---

## 11. Wiring it into your portfolio (later)

Once deployed, it slots into the new **Projects** page:

```json
{
  "name": "RAG Document Q&A (Databricks Mosaic AI)",
  "blurb": "Governed RAG over private docs: UC Volumes + Delta + Vector Search Delta Sync, Foundation Model APIs, evaluated with MLflow Agent Evaluation and deployed to Model Serving.",
  "stack": ["Databricks", "Mosaic AI Vector Search", "Foundation Model APIs", "MLflow", "Unity Catalog", "LangChain"],
  "repo": "https://github.com/AmmarAsdaque/rag-doc-qa",
  "highlights": ["Delta Sync auto-embedding index", "Citation-grounded answers", "Agent Evaluation + one-command deploy"]
}
```

---

### Where to pull me in
- Vector Search index won't go ONLINE, or sync errors.
- `databricks-langchain` import/signature changes vs. these snippets.
- Models-from-code logging or the deploy step.
- Designing the eval set and reading Agent Evaluation metrics.
- When ready to wire it into the Projects page.

---

## Appendix A — Corpus: deep-learning research papers

The corpus is a curated set of foundational deep-learning papers (Transformer, ResNet, BERT, GPT-3, ViT, DDPM, LoRA, RAG, …). Scaffolded files in this repo:

| File | Purpose |
|---|---|
| `papers.csv` | 17 papers: `arxiv_id, short_name, title, year`. Edit to add/remove papers. |
| `scripts/download_papers.py` | Polite arXiv downloader → saves `<short_name>__<arxiv_id>.pdf` into a target dir (local or a UC Volume). Skips any failed/404 ID. |
| `notebooks/01_ingest_and_chunk_papers.py` | Section-aware PDF parsing (PyMuPDF) + metadata + Delta write with CDF. |
| `data/eval/eval_set.jsonl` | ~20 eval rows: per-paper facts, two out-of-scope (tests "I don't know"), one cross-document synthesis. |

**Licensing — important.** arXiv papers carry a mix of licenses, many *not* Creative Commons. **Do not commit the PDFs** to a public repo. Commit `papers.csv` + the downloader and fetch at ingest time. The downloader sets a User-Agent, uses `export.arxiv.org`, and sleeps 3s between requests per arXiv's bulk-access etiquette.

**Run order for the papers path:**

```bash
# 1) fetch PDFs into the UC Volume (run from a notebook or locally then upload)
python scripts/download_papers.py --out /Volumes/main/rag_demo/docs

# 2) then run the notebooks in order:
#    01_ingest_and_chunk_papers.py  -> Delta chunks table (title/section/page metadata)
#    02_create_vector_index.py      -> Vector Search Delta Sync index
#    03_build_and_log_chain.py      -> log + trace the chain
#    04_evaluate.py                 -> Agent Evaluation against data/eval/eval_set.jsonl
#    05_deploy.py                   -> deploy to Model Serving
```

**Why papers need special parsing.** Scientific PDFs are multi-column with equations, tables, and reference lists; naive extraction scrambles reading order. The notebook uses PyMuPDF with a section-header heuristic and keeps `title`, `arxiv_id`, `section`, and `page` in the chunk metadata so citations read like `[Attention Is All You Need, §Method, p.3]`. For production-grade structure, upgrade the parser to **GROBID**, **Nougat**, or Databricks **`ai_parse_document`** (keep the same output columns so steps 02–05 are unchanged). Chunk by **section**, not blind character count, and drop the bibliography — it's retrieval noise.

**Citations metadata payoff.** Because each chunk carries `arxiv_id` and `title`, you also get metadata-filtered retrieval for free (e.g., "answer only from the ResNet paper") and clean, verifiable citations — a strong thing to demo on the portfolio.

---

## Sources
- [databricks-langchain · PyPI](https://pypi.org/project/databricks-langchain/)
- [LangChain on Databricks for LLM development](https://docs.databricks.com/aws/en/large-language-models/langchain)
- [Mosaic AI Vector Search](https://docs.databricks.com/aws/en/vector-search/vector-search)
- [RAG on Databricks](https://docs.databricks.com/aws/en/generative-ai/retrieval-augmented-generation)
- [Connect agents to unstructured data (VectorSearchRetrieverTool)](https://docs.databricks.com/aws/en/generative-ai/agent-framework/unstructured-retrieval-tools)
- [databricks/genai-cookbook (end-to-end RAG samples)](https://github.com/databricks/genai-cookbook)
