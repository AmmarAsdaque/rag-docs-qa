# Databricks notebook source
# MAGIC %md
# MAGIC # 02 · Create Vector Search endpoint + Delta Sync index
# MAGIC
# MAGIC Builds a **managed-embeddings Delta Sync index** over the chunks table from
# MAGIC notebook 01. Databricks computes embeddings with `databricks-gte-large-en`
# MAGIC and keeps the index in sync with the Delta table automatically.
# MAGIC
# MAGIC Prereqs: notebook 01 has written `CHUNKS_TABLE` with Change Data Feed ON,
# MAGIC and you have permission to create a Vector Search endpoint.

# COMMAND ----------
# MAGIC %pip install -U databricks-vectorsearch
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import time
from databricks.vector_search.client import VectorSearchClient

from config import VS_ENDPOINT, VS_INDEX, CHUNKS_TABLE, EMBEDDING_ENDPOINT

vsc = VectorSearchClient(disable_notice=True)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 1) Create the endpoint if it doesn't already exist, then wait until ONLINE

# COMMAND ----------
def endpoint_exists(name: str) -> bool:
    try:
        existing = [e["name"] for e in vsc.list_endpoints().get("endpoints", [])]
        return name in existing
    except Exception:
        return False


if not endpoint_exists(VS_ENDPOINT):
    print(f"Creating endpoint {VS_ENDPOINT} ...")
    vsc.create_endpoint(name=VS_ENDPOINT, endpoint_type="STANDARD")
else:
    print(f"Endpoint {VS_ENDPOINT} already exists.")

# poll until ONLINE
while True:
    state = vsc.get_endpoint(VS_ENDPOINT)["endpoint_status"]["state"]
    print("endpoint state:", state)
    if state == "ONLINE":
        break
    if state in ("OFFLINE", "FAILED"):
        raise RuntimeError(f"Endpoint {VS_ENDPOINT} entered state {state}")
    time.sleep(30)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 2) Make sure Change Data Feed is enabled on the source table
# MAGIC (Delta Sync requires it — notebook 01 sets this, re-asserting here is harmless.)

# COMMAND ----------
spark.sql(
    f"ALTER TABLE {CHUNKS_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)"
)
print("CDF enabled on", CHUNKS_TABLE)

# COMMAND ----------
# MAGIC %md
# MAGIC ### 3) Create the Delta Sync index (managed embeddings) if it doesn't exist

# COMMAND ----------
def index_exists(endpoint: str, index_name: str) -> bool:
    try:
        names = [i["name"] for i in vsc.list_indexes(endpoint).get("vector_indexes", [])]
        return index_name in names
    except Exception:
        return False


if not index_exists(VS_ENDPOINT, VS_INDEX):
    print(f"Creating Delta Sync index {VS_INDEX} ...")
    index = vsc.create_delta_sync_index(
        endpoint_name=VS_ENDPOINT,
        index_name=VS_INDEX,
        source_table_name=CHUNKS_TABLE,
        pipeline_type="TRIGGERED",                 # manual .sync(); use "CONTINUOUS" for auto
        primary_key="chunk_id",
        embedding_source_column="content",
        embedding_model_endpoint_name=EMBEDDING_ENDPOINT,
        # If your SDK version supports it, sync metadata columns so they're
        # returned at query time (needed for citations). Uncomment if available:
        # columns_to_sync=["chunk_id", "content", "title", "arxiv_id",
        #                  "short_name", "section", "page", "source"],
    )
else:
    print(f"Index {VS_INDEX} already exists — fetching handle.")
    index = vsc.get_index(VS_ENDPOINT, VS_INDEX)

# block until the index has finished its initial embedding + build
index.wait_until_ready(verbose=True)
print("Index is ready.")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 4) (TRIGGERED only) refresh after new data lands in the chunks table

# COMMAND ----------
# Run this whenever notebook 01 re-writes the table:
index.sync()
print("Sync triggered.")

# COMMAND ----------
# MAGIC %md
# MAGIC ### 5) Smoke test — does retrieval return sensible chunks?

# COMMAND ----------
results = index.similarity_search(
    query_text="What architecture does Attention Is All You Need introduce?",
    columns=["chunk_id", "title", "section", "page", "content"],
    num_results=4,
)

for row in results.get("result", {}).get("data_array", []):
    # row is a list aligned to the `columns` order above (+ a trailing score)
    chunk_id, title, section, page, content = row[0], row[1], row[2], row[3], row[4]
    print(f"\n— {title} | {section} | p.{page} | id={chunk_id}")
    print(content[:240].replace("\n", " "), "...")
