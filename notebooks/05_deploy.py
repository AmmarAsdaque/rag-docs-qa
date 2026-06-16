# Databricks notebook source
# MAGIC %md
# MAGIC # 05 · Register to Unity Catalog & deploy to Model Serving
# MAGIC
# MAGIC Registers the logged chain as a UC model, then deploys it with the Mosaic AI
# MAGIC Agent Framework. You get a serving endpoint (REST) plus a Review App for
# MAGIC collecting human feedback.
# MAGIC
# MAGIC **Prereq:** the model must have been logged **with `resources=[...]`** (LLM
# MAGIC endpoint + Vector Search index) — that's now in notebook 03. If you logged
# MAGIC before adding resources, re-run notebook 03 first, then use the new run here.

# COMMAND ----------
# MAGIC %pip install -U "mlflow[databricks]" databricks-agents "databricks-vectorsearch<0.74" databricks-langchain langchain langchain-core
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import mlflow
from databricks import agents
from config import CATALOG, SCHEMA   # or hardcode below

mlflow.set_registry_uri("databricks-uc")
UC_MODEL = f"{CATALOG}.{SCHEMA}.rag_agent"

# COMMAND ----------
# MAGIC %md
# MAGIC ### Pick the run to deploy
# MAGIC Paste the `model_uri` from notebook 03, or leave the placeholder to use the
# MAGIC latest `rag-chain` run.

# COMMAND ----------
MODEL_URI = "runs:/PASTE_RUN_ID/chain"

if "PASTE_RUN_ID" in MODEL_URI:
    runs = mlflow.search_runs(
        filter_string="tags.mlflow.runName = 'rag-chain'",
        order_by=["start_time DESC"],
        max_results=1,
    )
    assert len(runs), "No 'rag-chain' run found — run notebook 03 first."
    MODEL_URI = f"runs:/{runs.iloc[0]['run_id']}/chain"
print("deploying:", MODEL_URI)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Register the model version in Unity Catalog

# COMMAND ----------
registered = mlflow.register_model(model_uri=MODEL_URI, name=UC_MODEL)
print("registered:", UC_MODEL, "version", registered.version)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Deploy — Path A: standard Model Serving (works without inference tables)
# MAGIC `agents.deploy` auto-enables an inference table, which some workspace tiers
# MAGIC don't support ("Inference table is not currently supported..."). A plain
# MAGIC serving endpoint avoids that. The model was logged with `resources`, so
# MAGIC Serving auto-provisions the Vector Search + LLM credentials.
# MAGIC You lose the Review App / auto-monitoring, but get a live REST endpoint.

# COMMAND ----------
from mlflow.deployments import get_deploy_client

client = get_deploy_client("databricks")
ENDPOINT_NAME = "rag-doc-qa"

client.create_endpoint(
    name=ENDPOINT_NAME,
    config={
        "served_entities": [{
            "entity_name": UC_MODEL,
            "entity_version": registered.version,
            "workload_size": "Small",
            "scale_to_zero_enabled": True,
        }],
    },
)
print("creating endpoint:", ENDPOINT_NAME, "— watch the Serving UI for Ready")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Deploy — Path B: Agent Framework (only if your workspace supports inference tables)
# MAGIC Richer: adds a Review App + monitoring. Comment out Path A if you use this.

# COMMAND ----------
# deployment = agents.deploy(UC_MODEL, registered.version, scale_to_zero=True)
# print("endpoint:", deployment.endpoint_name)
# print("review app:", getattr(deployment, "review_app_url", "see Serving UI"))

# COMMAND ----------
# MAGIC %md
# MAGIC ### Query the live endpoint (once it shows Ready in the Serving UI)
# MAGIC `mlflow.deployments` `client.predict` mis-parses this model's string output
# MAGIC (`dictionary update sequence ...`), so query over REST and read `predictions`.
# MAGIC Accepted body: `{"inputs": {"messages": [...]}}` -> `{"predictions": ["..."]}`.

# COMMAND ----------
import json, requests

ENDPOINT_NAME = "rag-doc-qa"
_ctx = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
_HOST = _ctx.apiUrl().get()
_TOKEN = _ctx.apiToken().get()


def ask(question: str) -> str:
    r = requests.post(
        f"{_HOST}/serving-endpoints/{ENDPOINT_NAME}/invocations",
        headers={"Authorization": f"Bearer {_TOKEN}", "Content-Type": "application/json"},
        data=json.dumps({"inputs": {"messages": [{"role": "user", "content": question}]}}),
    )
    r.raise_for_status()
    return r.json()["predictions"][0]


print(ask("What does the ResNet paper propose?"))
print(ask("How does LoRA adapt large models efficiently?"))
print(ask("What is the current price of Databricks Vector Search?"))  # should refuse

# COMMAND ----------
# MAGIC %md
# MAGIC If the endpoint errors at query time with an auth/permission failure reaching
# MAGIC Vector Search or the LLM endpoint, the resource auto-auth didn't apply on this
# MAGIC tier. Fix by passing a token via `environment_vars` when creating the endpoint:
# MAGIC `{"DATABRICKS_HOST": "...", "DATABRICKS_TOKEN": "{{secrets/<scope>/<key>}}"}`.

# COMMAND ----------
# MAGIC %md
# MAGIC ### Cleanup (optional — stops billing for the endpoint)
# MAGIC ```python
# MAGIC agents.delete_deployment(UC_MODEL, registered.version)
# MAGIC ```
