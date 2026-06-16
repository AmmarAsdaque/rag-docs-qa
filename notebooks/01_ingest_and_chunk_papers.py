# Databricks notebook source
# MAGIC %md
# MAGIC # 01 · Ingest & chunk deep-learning papers -> Delta
# MAGIC
# MAGIC Reads PDFs from a Unity Catalog Volume, parses them **section-aware** with
# MAGIC rich metadata (title, arXiv id, section, page), and writes a Delta chunks
# MAGIC table with Change Data Feed enabled (required for a Vector Search Delta Sync index).
# MAGIC
# MAGIC Parser used here: **PyMuPDF** (fast, good page text). For higher-quality
# MAGIC scientific structure (clean sections + separated references), swap in
# MAGIC **GROBID** or Databricks **`ai_parse_document`** — see the markdown at the bottom.

# COMMAND ----------
# MAGIC %md
# MAGIC **Important:** uninstall the unrelated PyPI package `fitz` first — it shadows
# MAGIC PyMuPDF (both import as `fitz`) and causes `ModuleNotFoundError: No module named 'frontend'`.
# MAGIC We install PyMuPDF and import it as `pymupdf` to avoid the clash entirely.

# COMMAND ----------
# MAGIC %pip uninstall -y fitz
# MAGIC %pip install -U pymupdf langchain-text-splitters
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import re
import pymupdf  # PyMuPDF (import as pymupdf, NOT fitz, to dodge the rogue 'fitz' package)
from pathlib import Path
from pyspark.sql import Row
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CATALOG, SCHEMA, VOLUME, CHUNKS_TABLE  # noqa: E402

VOLUME_PATH = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"

spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")

# COMMAND ----------
# MAGIC %md
# MAGIC ### Paper metadata (self-contained — no external papers.csv needed online)

# COMMAND ----------
# arxiv_id -> {title, year}. The PDF filenames already carry short_name + arxiv_id.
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

# Heuristic for section headers in ML papers: numbered or known section names.
SECTION_RE = re.compile(
    r"^\s*(\d+(\.\d+)*\s+[A-Z][\w \-]{2,60}|"
    r"Abstract|Introduction|Related Work|Background|Method(s|ology)?|"
    r"Approach|Experiments?|Results?|Discussion|Conclusion(s)?|References)\s*$"
)

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def parse_pdf(local_path):
    """Yield (section, page, text_block) tuples with a running section label."""
    doc = pymupdf.open(local_path)
    current_section = "Front Matter"
    for page_num, page in enumerate(doc, start=1):
        text = page.get_text("text")
        for line in text.splitlines():
            if SECTION_RE.match(line.strip()):
                current_section = line.strip()
        yield current_section, page_num, text
    doc.close()


def filename_meta(fname):
    # filename pattern: "<short_name>__<arxiv_id>.pdf"
    stem = Path(fname).stem
    short, _, arxiv_id = stem.partition("__")
    m = meta.get(arxiv_id, {})
    return {
        "arxiv_id": arxiv_id,
        "short_name": short,
        "title": m.get("title", short),
        "year": m.get("year", ""),
    }

# COMMAND ----------
# MAGIC %md
# MAGIC ### Build chunk rows (driver-side loop is fine for ~dozens of PDFs;
# MAGIC ### use a pandas UDF over `binaryFile` for thousands).

# COMMAND ----------
rows = []
pdf_files = list(Path(VOLUME_PATH).glob("*.pdf"))
print(f"found {len(pdf_files)} PDFs in {VOLUME_PATH}")

for f in pdf_files:
    fm = filename_meta(f.name)
    for section, page, page_text in parse_pdf(str(f)):
        for j, chunk in enumerate(splitter.split_text(page_text)):
            if len(chunk.strip()) < 40:        # drop tiny/garbage fragments
                continue
            rows.append(Row(
                chunk_id=f"{fm['arxiv_id']}:p{page}:{section[:24]}:{j}",  # deterministic -> idempotent
                content=chunk,
                title=fm["title"],
                arxiv_id=fm["arxiv_id"],
                short_name=fm["short_name"],
                section=section,
                page=page,
                source=f"{fm['title']} (arXiv:{fm['arxiv_id']})",
            ))

df = spark.createDataFrame(rows)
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
# MAGIC ## Upgrading the parser (recommended for production)
# MAGIC
# MAGIC PyMuPDF gives page text but its section detection is heuristic. For clean,
# MAGIC citation-grade structure:
# MAGIC
# MAGIC - **GROBID** — run the GROBID service, POST each PDF to `/api/processFulltextDocument`,
# MAGIC   parse the returned TEI XML into title / abstract / sections / references.
# MAGIC - **`ai_parse_document`** — Databricks-native document parsing callable from
# MAGIC   SQL/Spark; check the current output schema in the docs and map it to the same columns.
# MAGIC - **Nougat** — academic-PDF OCR to Markdown that preserves equations/LaTeX.
# MAGIC
# MAGIC Whichever you use, keep the **same output columns** (chunk_id, content, title,
# MAGIC arxiv_id, section, page, source) so steps 02–05 don't change.
