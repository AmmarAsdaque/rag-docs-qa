# Databricks notebook source
# MAGIC %md
# MAGIC # 04 · Evaluate the RAG chain (Mosaic AI Agent Evaluation)
# MAGIC
# MAGIC Scores the chain logged in notebook 03 against a curated eval set using
# MAGIC built-in LLM judges (correctness, relevance, groundedness, safety).
# MAGIC
# MAGIC Primary path: **`mlflow.genai.evaluate()`** (MLflow 3). A fallback cell uses
# MAGIC the classic **`mlflow.evaluate(model_type="databricks-agent")`** (MLflow 2).
# MAGIC
# MAGIC The eval set is **inlined** below so the notebook runs online with no file path.

# COMMAND ----------
# MAGIC %pip install -U "mlflow[databricks]" databricks-agents "databricks-vectorsearch<0.74" databricks-langchain langchain langchain-core
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import mlflow

mlflow.langchain.autolog()   # needed so RetrievalGroundedness sees the retriever spans

# COMMAND ----------
# MAGIC %md
# MAGIC ### Point at the model logged in notebook 03
# MAGIC Paste the `model_uri` that notebook 03 printed (looks like `runs:/<run_id>/chain`).
# MAGIC If you leave the placeholder, the cell grabs the latest `rag-chain` run for you.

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
print("evaluating:", MODEL_URI)

model = mlflow.langchain.load_model(MODEL_URI)

# COMMAND ----------
# MAGIC %md
# MAGIC ### Eval set (inlined): per-paper facts, out-of-scope, and one cross-doc synthesis

# COMMAND ----------
EVAL = [
    ("What architecture does 'Attention Is All You Need' introduce?",
     "The Transformer, an architecture based entirely on attention mechanisms, dispensing with recurrence and convolutions."),
    ("What BLEU score did the Transformer achieve on the WMT 2014 English-to-German task?",
     "28.4 BLEU."),
    ("What problem is Batch Normalization designed to reduce?",
     "Internal covariate shift; it normalizes layer inputs to stabilize and speed up training."),
    ("What is the core idea behind ResNet?",
     "Residual learning using shortcut (skip) connections, enabling training of very deep networks."),
    ("Which two moment estimates does the Adam optimizer maintain?",
     "Estimates of the first moment (mean) and the second moment (uncentered variance) of the gradients."),
    ("How does LoRA adapt large pretrained models efficiently?",
     "It freezes pretrained weights and injects trainable low-rank decomposition matrices, drastically reducing trainable parameters."),
    ("What is the training objective in Generative Adversarial Networks?",
     "A minimax game between a generator and a discriminator, where the generator tries to fool the discriminator."),
    ("How does BERT's pretraining differ from earlier language models?",
     "BERT uses deep bidirectional pretraining with masked language modeling (and next-sentence prediction), unlike left-to-right models."),
    ("What is chain-of-thought prompting?",
     "Prompting an LLM to generate intermediate reasoning steps, which improves performance on complex reasoning tasks."),
    ("What does the Vision Transformer (ViT) paper demonstrate?",
     "That a pure transformer on image patches can match or exceed CNNs on image classification when trained at sufficient scale."),
    ("What task is U-Net designed for, and what is its key architectural feature?",
     "Biomedical image segmentation, using an encoder-decoder structure with skip connections."),
    ("What representations does word2vec learn, and what are its two variants?",
     "Distributed word vectors; the two variants are CBOW and skip-gram."),
    ("How do Denoising Diffusion Probabilistic Models generate samples?",
     "By learning to reverse a gradual noising process, denoising step by step from random noise to a data sample."),
    ("What does the RAG paper combine for knowledge-intensive tasks?",
     "A parametric seq2seq generator with non-parametric retrieval from a dense vector index (e.g., Wikipedia)."),
    ("What scaling behavior does the GPT-3 paper highlight?",
     "That a 175B-parameter LM can perform many tasks few-shot from in-context examples, without gradient updates."),
    ("How does Layer Normalization differ from Batch Normalization?",
     "It normalizes across the features of a single example rather than across the batch, helping RNNs and small batches."),
    ("Which paper introduced sequence-to-sequence learning and what architecture did it use?",
     "The Seq2Seq paper, using multilayered LSTM encoder-decoder networks."),
    ("What is the current pricing of Databricks Vector Search?",
     "This is not covered in the provided documents; the assistant should say it does not know."),
    ("Who is the current CEO of OpenAI?",
     "This is not covered in the provided papers; the assistant should say it does not know."),
    ("Summarize the trend from word2vec to the Transformer to GPT-3 in how models use context.",
     "word2vec learns static word vectors; seq2seq/LSTM add sequential context; the Transformer uses self-attention for parallel long-range context; GPT-3 scales this to enable few-shot in-context learning."),
]

# COMMAND ----------
# MAGIC %md
# MAGIC ## Evaluate via pre-generated traces
# MAGIC
# MAGIC The `predict_fn=...` path of `mlflow.genai.evaluate` hits a known bug
# MAGIC (`'NoneType' object has no attribute 'info'`, mlflow#18284) where the eval
# MAGIC row gets no trace. Generating traces first and evaluating *those* avoids it —
# MAGIC every row then has a real trace. We attach each expected answer to its trace
# MAGIC as an expectation so `Correctness` works.

# COMMAND ----------
from mlflow.genai.scorers import (
    Correctness,
    RelevanceToQuery,
    RetrievalGroundedness,
    Safety,
)

mlflow.langchain.autolog()   # so each model.invoke logs a trace

# 1) run the model once per question; attach the expected answer as an expectation
with mlflow.start_run(run_name="rag-predictions") as run:
    for q, expected in EVAL:
        model.invoke({"messages": [{"role": "user", "content": q}]})
        tid = mlflow.get_last_active_trace_id()
        mlflow.log_expectation(trace_id=tid, name="expected_response", value=expected)
    run_id = run.info.run_id

# 2) pull those traces
traces = mlflow.search_traces(run_id=run_id)
print(len(traces), "traces")

# 3) evaluate the traces directly (no predict_fn)
results = mlflow.genai.evaluate(
    data=traces,
    scorers=[Correctness(), RelevanceToQuery(), RetrievalGroundedness(), Safety()],
)
print(results.metrics)
# Per-row verdicts + judge rationales are on the Evaluation tab of this run.

# COMMAND ----------
# MAGIC %md
# MAGIC ### Version cushions
# MAGIC - If `mlflow.get_last_active_trace_id()` is missing → use
# MAGIC   `mlflow.get_last_active_trace().info.trace_id`.
# MAGIC - If `search_traces(run_id=...)` is empty → use
# MAGIC   `mlflow.search_traces(experiment_ids=[run.info.experiment_id])`.
