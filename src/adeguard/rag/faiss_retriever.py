"""Standalone FAISS retriever over the VAERS index (no LLM)."""

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from adeguard.config import EMBEDDING_MODEL, FAISS_INDEX_PATH, METADATA_PKL_PATH


class VaersFaissRetriever:
    def __init__(
        self,
        index_path: str = str(FAISS_INDEX_PATH),
        meta_path: str = str(METADATA_PKL_PATH),
        embedding_model: str = EMBEDDING_MODEL,
        top_k: int = 10,
    ):
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))

        # Load metadata (DataFrame with at least 'content' or similar)
        self.meta_df = pd.read_pickle(meta_path)

        # Embedding model (same as used for index build)
        self.model = SentenceTransformer(embedding_model)

        self.top_k = top_k

    def embed_query(self, query: str) -> np.ndarray:
        emb = self.model.encode([query], convert_to_numpy=True).astype("float32")
        # Normalize like we did for docs (cosine similarity)
        norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        emb = emb / norm
        return emb

    def retrieve(self, query: str, top_k: int | None = None) -> pd.DataFrame:
        if top_k is None:
            top_k = self.top_k

        q_emb = self.embed_query(query)
        D, I = self.index.search(q_emb, top_k)
        idxs = I[0]
        scores = D[0]

        docs = self.meta_df.iloc[idxs].copy()
        docs["score"] = scores
        return docs
