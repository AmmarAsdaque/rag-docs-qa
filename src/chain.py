"""
RAG chain (models-from-code entry point).

Retrieval uses a VectorSearchClient WE construct with disable_notice=True, so the
"[NOTICE] Using a notebook authentication token..." message never fires (the
DatabricksVectorSearch wrapper builds its own client without that flag, which is
why disable_notice / logging tweaks elsewhere don't silence it).

LLM is ChatDatabricks. Requires `databricks-vectorsearch < 0.74` (newer builds
removed VectorSearchIndex from databricks.vector_search.client).

Input: a question string OR chat format {"messages": [{"role","content"}]}.
Output: an answer string with inline [n] citations.
"""
import mlflow
from databricks.vector_search.client import VectorSearchClient
from databricks_langchain import ChatDatabricks
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- config: keep in sync with config.py ---
VS_ENDPOINT = "rag-project-endpoint"
VS_INDEX = "rag_project1.vector_store.docs_index"
LLM_ENDPOINT = "databricks-meta-llama-3-3-70b-instruct"
TOP_K = 6   # raised from 4 for better recall
RETURN_COLUMNS = ["chunk_id", "title", "section", "page", "source", "content"]

mlflow.models.set_retriever_schema(
    primary_key="chunk_id", text_column="content", doc_uri="source"
)

# We own the only client -> disable_notice=True actually takes effect.
_vsc = VectorSearchClient(disable_notice=True)
_index = _vsc.get_index(endpoint_name=VS_ENDPOINT, index_name=VS_INDEX)


@mlflow.trace(span_type="RETRIEVER", name="vector_search")
def retrieve(question):
    resp = _index.similarity_search(
        query_text=question, columns=RETURN_COLUMNS, num_results=TOP_K
    )
    rows = resp.get("result", {}).get("data_array", []) or []
    docs = []
    for row in rows:
        rec = dict(zip(RETURN_COLUMNS, row))  # trailing score dropped by zip
        docs.append(
            Document(
                page_content=rec.get("content", ""),
                metadata={k: rec.get(k) for k in
                          ("chunk_id", "title", "section", "page", "source")},
            )
        )
    return docs


def extract_question(model_input):
    if isinstance(model_input, str):
        return model_input
    messages = model_input.get("messages", [])
    if messages:
        return messages[-1]["content"]
    return model_input.get("question", "")


def format_context(docs):
    return "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source', '?')}, "
        f"{d.metadata.get('section', '?')}, p.{d.metadata.get('page', '?')})\n"
        f"{d.page_content}"
        for i, d in enumerate(docs, start=1)
    )


prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a precise research assistant answering questions about deep-learning papers. "
     "Use ONLY the numbered context blocks below to answer — do not use any outside knowledge. "
     "If the context does not contain the answer, reply EXACTLY with: "
     "\"I don't know based on the provided documents.\" and nothing else. "
     "Keep the answer concise and cite every claim inline as [n], where n is the context block number."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])

llm = ChatDatabricks(endpoint=LLM_ENDPOINT, temperature=0.1)

chain = (
    RunnableLambda(extract_question)
    | {"context": RunnableLambda(retrieve) | format_context, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

mlflow.models.set_model(chain)
