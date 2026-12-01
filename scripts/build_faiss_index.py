"""Step 2 - Build the FAISS vector index.

Input:
  data/raw/Sample_vaers_data.csv

Output:
  data/index/vaers_faiss.index      (IndexFlatIP over L2-normalized MiniLM embeddings = cosine)
  data/index/vaers_metadata.parquet (one row per vector, same order as the index)

Usage:
    python scripts/build_faiss_index.py
"""

import logging

import numpy as np
import pandas as pd
import faiss
from tqdm.auto import tqdm
import torch
from sentence_transformers import SentenceTransformer

from adeguard.config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    INDEX_DIR,
    METADATA_PARQUET_PATH,
    SAMPLE_CSV_PATH,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


DATA_PATH = SAMPLE_CSV_PATH
OUT_DIR = INDEX_DIR
OUT_INDEX = FAISS_INDEX_PATH
OUT_META = METADATA_PARQUET_PATH
EMBED_MODEL = EMBEDDING_MODEL
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def load_data() -> pd.DataFrame:
    logger.info(f"Loading VAERS CSV from {DATA_PATH} ...")
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Basic cleaning
    df["SYMPTOM_TEXT"] = df["SYMPTOM_TEXT"].fillna("No symptoms reported")
    df["SYMPTOMS_STRUCT"] = df["SYMPTOMS_STRUCT"].fillna("No structured symptoms")
    df["VAX_NAME"] = df["VAX_NAME"].fillna("Unknown vaccine")
    df["VAX_TYPE"] = df["VAX_TYPE"].fillna("Unknown type")
    df["VAX_MANU"] = df["VAX_MANU"].fillna("Unknown manufacturer")
    df["SEX"] = df["SEX"].fillna("Unknown")
    df["AGE_YRS"] = df["AGE_YRS"].fillna(0)

    # text normalization
    text_cols = [
        "SYMPTOM_TEXT",
        "SYMPTOMS_STRUCT",
        "VAX_NAME",
        "VAX_TYPE",
        "VAX_MANU",
        "SYMPTOM1",
        "SEX",
    ]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    logger.info(f"Loaded data shape: {df.shape}")
    return df


def build_doc_text(df: pd.DataFrame) -> pd.Series:
    """
    Build a single doc_text field per row used for embeddings + RAG context.
    """
    def make_text(row):
        return f"""
VAERS ADVERSE EVENT REPORT
==================================================
VAERS_ID: {row.get('VAERS_ID', '')}
YEAR: {row.get('YEAR', '')}
AGE_YRS: {row.get('AGE_YRS', '')}
SEX: {row.get('SEX', '')}
VAX_TYPE: {row.get('VAX_TYPE', '')}
VAX_NAME: {row.get('VAX_NAME', '')}
VAX_MANU: {row.get('VAX_MANU', '')}
SYMPTOM_TEXT: {row.get('SYMPTOM_TEXT', '')}
SYMPTOMS_STRUCT: {row.get('SYMPTOMS_STRUCT', '')}
SYMPTOM1: {row.get('SYMPTOM1', '')}
L_THREAT: {row.get('L_THREAT', '')}
DIED: {row.get('DIED', '')}
        """.strip()

    logger.info("Building doc_text column ...")
    return df.apply(make_text, axis=1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    df["doc_text"] = build_doc_text(df)

    texts = df["doc_text"].tolist()
    n_docs = len(texts)

    logger.info(f"Number of documents to embed: {n_docs}")

    logger.info(f"Loading embedding model: {EMBED_MODEL}")
    model = SentenceTransformer(EMBED_MODEL, device=DEVICE)
    dim = model.get_sentence_embedding_dimension()
    logger.info(f"Embedding dimension: {dim}")

    all_embs = np.zeros((n_docs, dim), dtype="float32")

    batch_size = 64
    for start in tqdm(range(0, n_docs, batch_size), desc="Embedding"):
        end = min(start + batch_size, n_docs)
        batch_texts = texts[start:end]
        emb = model.encode(
            batch_texts,
            batch_size=len(batch_texts),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        all_embs[start:end] = emb.astype("float32")

    # Normalize for cosine similarity
    norms = np.linalg.norm(all_embs, axis=1, keepdims=True) + 1e-9
    all_embs = all_embs / norms

    logger.info(f"Final embeddings shape: {all_embs.shape}")

    # Build FAISS index (inner product = cosine)
    index = faiss.IndexFlatIP(dim)
    index.add(all_embs)

    logger.info(f"Saving FAISS index to {OUT_INDEX} ...")
    faiss.write_index(index, str(OUT_INDEX))

    # Build clean metadata DataFrame
    meta_cols = [
        "VAERS_ID",
        "YEAR",
        "AGE_YRS",
        "SEX",
        "VAX_TYPE",
        "VAX_NAME",
        "VAX_MANU",
        "SYMPTOM_TEXT",
        "SYMPTOMS_STRUCT",
        "SYMPTOM1",
        "L_THREAT",
        "DIED",
        "doc_text",
    ]
    meta_cols = [c for c in meta_cols if c in df.columns]
    meta_df = df[meta_cols].reset_index(drop=True)

    logger.info(f"Saving metadata to {OUT_META} with shape {meta_df.shape} ...")
    meta_df.to_parquet(OUT_META, index=False)

    logger.info("✅ Done building FAISS index + metadata.")


if __name__ == "__main__":
    main()
