# Databricks notebook source
# MAGIC %md
# MAGIC # 03 · Build, trace & log the RAG chain
# MAGIC
# MAGIC Running online (pasting cells), there's no `src/chain.py` in the workspace.
# MAGIC So we **materialize `chain.py` in the notebook's working dir with `%%writefile`**
# MAGIC (the standard Databricks models-from-code pattern), then log it.

# COMMAND ----------
# MAGIC %pip install -U "databricks-vectorsearch<0.74" databricks-langchain mlflow
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
# MAGIC %md
# MAGIC ### Write the chain to `chain.py` in the current working directory
# MAGIC `%%writefile` must be the first line of the cell. Edit `VS_INDEX` /
# MAGIC `LLM_ENDPOINT` / `TOP_K` here to match your `config.py`.

# COMMAND ----------
# MAGIC %%writefile chain.py
# MAGIC import mlflow
# MAGIC from databricks_langchain import ChatDatabricks, DatabricksVectorSearch
# MAGIC from langchain_core.prompts import ChatPromptTemplate
# MAGIC from langchain_core.runnables import RunnableLambda, RunnablePassthrough
# MAGIC from langchain_core.output_parsers import StrOutputParser
# MAGIC
# MAGIC # --- config: keep in sync with config.py (inlined so the model is self-contained) ---
# MAGIC VS_INDEX = "main.rag_demo.docs_index"
# MAGIC LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
# MAGIC TOP_K = 4
# MAGIC
# MAGIC # Tell MLflow Tracing / Agent Evaluation which retriever fields are the doc text/uri.
# MAGIC mlflow.models.set_retriever_schema(
# MAGIC     primary_key="chunk_id",
# MAGIC     text_column="content",
# MAGIC     doc_uri="source",
# MAGIC )
# MAGIC
# MAGIC vector_store = DatabricksVectorSearch(
# MAGIC     index_name=VS_INDEX,
# MAGIC     text_column="content",
# MAGIC     columns=["chunk_id", "title", "section", "page", "source"],
# MAGIC )
# MAGIC retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
# MAGIC
# MAGIC
# MAGIC def extract_question(model_input):
# MAGIC     if isinstance(model_input, str):
# MAGIC         return model_input
# MAGIC     messages = model_input.get("messages", [])
# MAGIC     if messages:
# MAGIC         return messages[-1]["content"]
# MAGIC     return model_input.get("question", "")
# MAGIC
# MAGIC
# MAGIC def format_context(docs):
# MAGIC     return "\n\n".join(
# MAGIC         f"[{i}] (source: {d.metadata.get('source', '?')}, "
# MAGIC         f"{d.metadata.get('section', '?')}, p.{d.metadata.get('page', '?')})\n"
# MAGIC         f"{d.page_content}"
# MAGIC         for i, d in enumerate(docs, start=1)
# MAGIC     )
# MAGIC
# MAGIC
# MAGIC prompt = ChatPromptTemplate.from_messages([
# MAGIC     ("system",
# MAGIC      "You are a precise research assistant answering questions about deep-learning papers. "
# MAGIC      "Answer ONLY from the provided context. If the answer is not in the context, say you "
# MAGIC      "don't know. Cite sources inline as [n] using the numbered context blocks."),
# MAGIC     ("human", "Context:\n{context}\n\nQuestion: {question}"),
# MAGIC ])
# MAGIC
# MAGIC llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1)
# MAGIC
# MAGIC chain = (
# MAGIC     RunnableLambda(extract_question)
# MAGIC     | {"context": retriever | format_context, "question": RunnablePassthrough()}
# MAGIC     | prompt
# MAGIC     | llm
# MAGIC     | StrOutputParser()
# MAGIC )
# MAGIC
# MAGIC mlflow.models.set_model(chain)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Log the model (models-from-code) with tracing enabled

# COMMAND ----------
import os
import mlflow

mlflow.langchain.autolog()

chain_path = os.path.join(os.getcwd(), "chain.py")
print("logging chain from:", chain_path)
assert os.path.exists(chain_path), "chain.py not written — run the %%writefile cell above first."

input_example = {
    "messages": [{"role": "user", "content": "What does the ResNet paper propose?"}]
}

# Declare the Databricks resources the chain touches so the DEPLOYED model (nb 05)
# gets auto-provisioned credentials. Must match the names in chain.py.
from mlflow.models.resources import DatabricksVectorSearchIndex, DatabricksServingEndpoint

LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
VS_INDEX = "rag_project1.vector_store.docs_index"

with mlflow.start_run(run_name="rag-chain") as run:
    logged = mlflow.langchain.log_model(
        lc_model="chain.py",            # relative to CWD, where %%writefile put it
        artifact_path="chain",
        input_example=input_example,
        resources=[
            DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
            DatabricksVectorSearchIndex(index_name=VS_INDEX),
        ],
        pip_requirements=[
            "databricks-langchain",
            "databricks-vectorsearch<0.74",   # newer builds break the import
            "langchain",
            "langchain-core",
            "mlflow",
        ],
    )

print("run_id   :", run.info.run_id)
print("model_uri:", logged.model_uri)   # <-- copy this for notebooks 04 and 05

# COMMAND ----------
# MAGIC %md
# MAGIC ### Smoke test

# COMMAND ----------
model = mlflow.langchain.load_model(logged.model_uri)

for q in [
    "What problem does Batch Normalization address?",
    "How does LoRA adapt large models efficiently?",
    "What is the current price of Databricks Vector Search?",  # should say 'I don't know'
]:
    print("\nQ:", q)
    print("A:", model.invoke({"messages": [{"role": "user", "content": q}]}))
