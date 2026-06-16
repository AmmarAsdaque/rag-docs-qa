# Databricks notebook source
# MAGIC %md
# MAGIC # 01 (ai_parse_document) · Ingest & chunk papers -> Delta
# MAGIC
# MAGIC Layout-aware parsing with the native **`ai_parse_document`** function instead
# MAGIC of the PyMuPDF heuristic. It returns typed elements (`title`, `section_header`,
# MAGIC `text`, `table`, …) so we can chunk **by section** and keep clean metadata.
# MAGIC
# MAGIC Output columns are identical to the PyMuPDF notebook
# MAGIC (`chunk_id, content, title, arxiv_id, short_name, section, page, source`),
# MAGIC so notebooks 02–05 are unchanged.
# MAGIC
# MAGIC **Requirements:** Databricks Runtime 17.3+ **or** serverless environment
# MAGIC version 3+ (VARIANT support), and `ai_parse_document` availability in your region.

# COMMAND ----------
# MAGIC %pip install -U langchain-text-splitters
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import json

from pyspark.sql import Row
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CATALOG, SCHEMA, VOLUME, CHUNKS_TABLE

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Paper metadata (self-contained; filenames carry short_name + arxiv_id)

# COMMAND ----------
meta = {
    "1301.3781": {"title": "Efficient Estimation of Word Representations in Vector Space", "year": "2013"},
    "1406.2661": {"title": "Generative Adversarial Networks", "year": "2014"},
    "1409.1556": {"title": "Very Deep Convolutional Networks for Large-Scale Image Recognition", "year": "2014"},
    "1409.3215": {"title": "Sequence to Sequence Learning with Neural Networks", "year": "2014"},
    "1412.6980": {"title": "Adam: A Method for Stochastic Optimization", "year": "2014"},
    "1502.03167": {"title": "Batch Normalization", "year": "2015"},
    "1505.04597": {"title": "U-Net: Convolutional Networks for Biomedical Image Segmentation", "year": "2015"},
    "1512.03385": {"title": "Deep Residual Learning for Image Recognition", "year": "2015"},
    "1607.06450": {"title": "Layer Normalization", "year": "2016"},
    "1706.03762": {"title": "Attention Is All You Need", "year": "2017"},
    "1810.04805": {"title": "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", "year": "2018"},
    "2005.11401": {"title": "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", "year": "2020"},
    "2005.14165": {"title": "Language Models are Few-Shot Learners", "year": "2020"},
    "2006.11239": {"title": "Denoising Diffusion Probabilistic Models", "year": "2020"},
    "2010.11929": {"title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "year": "2020"},
    "2106.09685": {"title": "LoRA: Low-Rank Adaptation of Large Language Models", "year": "2021"},
    "2201.11903": {"title": "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", "year": "2022"},
}

# Element types we keep as body content, and the ones that start a new section.
CONTENT_TYPES = {"text", "title", "section_header", "caption", "table"}
SECTION_TYPES = {"title", "section_header"}
# Dropped as retrieval noise: page_header, page_footer, page_number, footnote, figure.

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def filename_meta(path):
    name = path.split("/")[-1]
    stem = name[:-4] if name.lower().endswith(".pdf") else name
    short, _, arxiv_id = stem.partition("__")
    m = meta.get(arxiv_id, {})
    return {
        "arxiv_id": arxiv_id,
        "short_name": short,
        "title": m.get("title", short),
        "year": m.get("year", ""),
    }


def page_of(el):
    bbox = el.get("bbox") or []
    if bbox:
        pid = bbox[0].get("page_id")
        if pid is not None:
            return pid + 1  # bbox page_id is 0-based
    return None


def build_rows(path, doc):
    """Walk ai_parse elements -> section-aware chunks with metadata."""
    fm = filename_meta(path)
    elements = (doc.get("document") or {}).get("elements") or []
    chunks = []  # (section, page, text)
    current_section = "Front Matter"
    buffer, buf_page = [], None

    def flush():
        nonlocal buffer, buf_page
        if buffer:
            text = "\n".join(buffer).strip()
            for chunk in splitter.split_text(text):
                if len(chunk.strip()) >= 40:
                    chunks.append((current_section, buf_page or 0, chunk))
        buffer, buf_page = [], None

    for el in elements:
        etype = el.get("type")
        content = el.get("content")
        if etype in SECTION_TYPES:
            flush()
            if content:
                current_section = content.strip()[:120]
            continue
        if etype in CONTENT_TYPES and content:
            if buf_page is None:
                buf_page = page_of(el)
            buffer.append(content)
    flush()

    rows = []
    for k, (section, page, chunk) in enumerate(chunks):
        rows.append(Row(
            chunk_id=f"{fm['arxiv_id']}:p{page}:{k}",   # deterministic -> idempotent
            content=chunk,
            title=fm["title"],
            arxiv_id=fm["arxiv_id"],
            short_name=fm["short_name"],
            section=section,
            page=page,
            source=f"{fm['title']} (arXiv:{fm['arxiv_id']})",
        ))
    return rows

# COMMAND ----------
# MAGIC %md
# MAGIC ### Parse all PDFs with `ai_parse_document`
# MAGIC VARIANT can't be collected directly in PySpark, so convert to JSON with
# MAGIC `to_json()` and parse on the driver (fine for dozens of papers).

# COMMAND ----------
sql = f"""
WITH parsed AS (
  SELECT path,
         ai_parse_document(content, map('version', '2.0')) AS parsed
  FROM READ_FILES('{VOLUME_PATH}/', format => 'binaryFile')
)
SELECT path, to_json(parsed) AS parsed_json
FROM parsed
"""
parsed_rows = spark.sql(sql).collect()
print(f"parsed {len(parsed_rows)} documents")

# COMMAND ----------
all_rows = []
for r in parsed_rows:
    all_rows += build_rows(r["path"], json.loads(r["parsed_json"]))

df = spark.createDataFrame(all_rows)
print("chunks:", df.count())
display(df.limit(5))

# COMMAND ----------
# MAGIC %md
# MAGIC ### Write Delta table with Change Data Feed (required for Delta Sync index)

# COMMAND ----------
(df.write.mode("overwrite")
   .option("delta.enableChangeDataFeed", "true")
   .option("overwriteSchema", "true")
   .saveAsTable(CHUNKS_TABLE))

spark.sql(f"ALTER TABLE {CHUNKS_TABLE} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
print(f"Wrote {CHUNKS_TABLE}")

# COMMAND ----------
# MAGIC %md
# MAGIC After this runs, go to **notebook 02** and `index.sync()` (the index will pick
# MAGIC up the rebuilt table), then re-log (03) and re-evaluate (04). Cleaner
# MAGIC section/page metadata should lift Groundedness and Correctness.
