import subprocess
from pathlib import Path
import logging
from typing import List, Dict, Any

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaRAG:
    def __init__(
        self,
        index_path: str = "data/vaers_faiss.index",
        metadata_path: str = "data/vaers_metadata.parquet",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        ollama_model: str = "llama3.2:3b",
        top_k: int = 5,
    ):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.ollama_model = ollama_model
        self.top_k = top_k

        logger.info(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model, device="mps")

        logger.info(f"Loading FAISS index from {self.index_path} ...")
        self.index = faiss.read_index(str(self.index_path))

        logger.info(f"Loading metadata from {self.metadata_path} ...")
        # ✅ metadata is a clean DataFrame now
        self.meta: pd.DataFrame = pd.read_parquet(self.metadata_path).reset_index(drop=True)
        logger.info(f"✅ Metadata loaded with shape {self.meta.shape}")

    # -------- Embedding + Retrieval --------

    def embed(self, text: str) -> np.ndarray:
        emb = self.embedding_model.encode([text], convert_to_numpy=True).astype("float32")
        # normalize for cosine
        norm = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
        emb = emb / norm
        return emb

    def retrieve(self, query: str, top_k: int | None = None) -> List[Dict[str, Any]]:
        if top_k is None:
            top_k = self.top_k

        q_emb = self.embed(query)
        D, I = self.index.search(q_emb, top_k)

        docs: List[Dict[str, Any]] = []
        for idx, dist in zip(I[0], D[0]):
            row = self.meta.iloc[int(idx)].to_dict()
            row["distance"] = float(dist)
            docs.append(row)

        return docs

    # -------- Generation via Ollama --------

    def _build_context_block(self, docs: List[Dict[str, Any]], max_chars: int = 6000) -> str:
        if not docs:
            return ""

        parts = []
        total_len = 0

        for d in docs:
            vaers_id = d.get("VAERS_ID", "")
            year = d.get("YEAR", "")
            vax_name = d.get("VAX_NAME", "")
            age = d.get("AGE_YRS", "")
            sex = d.get("SEX", "")

            header = (
                f"[VAERS_ID: {vaers_id}, Year: {year}, Vaccine: {vax_name}, "
                f"Age: {age}, Sex: {sex}]\n"
            )
            body = str(d.get("doc_text", d.get("SYMPTOM_TEXT", "")))

            chunk = header + body + "\n\n"
            if total_len + len(chunk) > max_chars:
                break

            parts.append(chunk)
            total_len += len(chunk)

        return "".join(parts)

    def _call_ollama(self, prompt: str) -> str:
        logger.info(f"⚙️ Calling Ollama model: {self.ollama_model}")
        try:
            result = subprocess.run(
                ["ollama", "run", self.ollama_model],
                input=prompt,
                text=True,
                capture_output=True,
            )
        except FileNotFoundError:
            return "Error: 'ollama' CLI not found. Make sure Ollama is installed and in PATH."

        if result.returncode != 0:
            logger.error(result.stderr)
            return f"Ollama error: {result.stderr}"

        return result.stdout

    def generate_answer(self, query: str, docs: List[Dict[str, Any]]) -> str:
        context_block = self._build_context_block(docs)

        if not context_block.strip():
            return "I couldn't build any context from the retrieved reports."

        prompt = f"""
You are an assistant specializing in vaccine safety and adverse drug event (ADE) analysis.

User query:
{query}

You are given a set of VAERS-style case reports below. Base your answer ONLY on this information.
Be honest about uncertainty and limitations (passive reporting, under-reporting, no proof of causality).

CASE REPORTS:
{context_block}

Please provide:
- A concise summary of the main adverse events described.
- Any visible patterns in vaccine type, age, or sex.
- Any serious outcomes (life-threatening events, deaths) if mentioned.
- A short note on limitations of interpreting this data.
"""

        return self._call_ollama(prompt)

    def ask(self, query: str, top_k: int | None = None):
        docs = self.retrieve(query, top_k=top_k)
        answer = self.generate_answer(query, docs)
        return answer, docs


if __name__ == "__main__":
    rag = OllamaRAG(
        index_path="data/vaers_faiss.index",
        metadata_path="data/vaers_metadata.parquet",
        ollama_model="llama3.2:3b",
        top_k=5,
    )

    test_query = "Summarize myocarditis cases after COVID-19 mRNA vaccination."
    ans, retrieved = rag.ask(test_query)

    print("\n================ RAG ANSWER ================\n")
    print(ans)
    print("\n=============== TOP HITS (IDs) =============\n")
    for d in retrieved:
        print("VAERS_ID:", d.get("VAERS_ID", ""), "| distance:", d["distance"])
