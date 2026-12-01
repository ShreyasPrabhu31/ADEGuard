"""LEGACY: early prototype using Unsloth + BioMistral-7B for generation.

Superseded by `adeguard.rag` (Ollama). Requires `unsloth` (not in
requirements.txt) and the artifacts produced by `legacy/unsloth_rag/build_index.py`.
"""

import faiss
import numpy as np
import pandas as pd
from pathlib import Path

from sentence_transformers import SentenceTransformer
from unsloth import FastLanguageModel
import torch

# === Paths ===
PROCESSED_DIR = Path(__file__).resolve().parent / "processed"

META_PATH   = PROCESSED_DIR / "meta.csv"
EMB_INDEX   = PROCESSED_DIR / "faiss_index.bin"

EMBED_MODEL_NAME = "sentence-transformers/embeddinggemma-300m-medical"
GEN_MODEL_NAME   = "BioMistral/BioMistral-7B"   # or clinical variant

class VaersRAG:
    def __init__(self,
                 meta_path=META_PATH,
                 index_path=EMB_INDEX,
                 emb_model_name=EMBED_MODEL_NAME,
                 gen_model_name=GEN_MODEL_NAME):

        # --- Metadata and FAISS ---
        self.meta = pd.read_csv(meta_path)
        self.index = faiss.read_index(str(index_path))

        # --- Embedding model ---
        self.emb_model = SentenceTransformer(emb_model_name)

        # --- Unsloth LLM (4-bit for M3 Air) ---
        print("Loading Unsloth model...")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=gen_model_name,
            max_seq_length=4096,
            dtype=None,                 # auto
            load_in_4bit=True,          # crucial for Mac Air
        )
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.model.to(self.device)

    # ---------- Retrieval ----------
    def retrieve(self, query: str, top_k: int = 10):
        q_emb = self.emb_model.encode([query], convert_to_numpy=True)
        distances, indices = self.index.search(q_emb, top_k)
        docs = self.meta.iloc[indices[0]].copy()
        return docs, distances[0]

    # ---------- Prompt building ----------
    def build_prompt(self, query: str, docs: pd.DataFrame) -> str:
        context_blocks = []
        for _, row in docs.iterrows():
            block = (
                f"[VAERS ID: {row['VAERS_ID']}, "
                f"Drug: {row.get('VAX_NAME','')}, "
                f"Type: {row.get('VAX_TYPE','')}, "
                f"Age: {row.get('AGE_YRS','')}, "
                f"Sex: {row.get('SEX','')}]\n"
                f"{row['doc_text']}"
            )
            context_blocks.append(block)

        context = "\n\n---\n\n".join(context_blocks)

        prompt = f"""You are a medical safety / pharmacovigilance assistant working on VAERS data.

You will receive:
- A user query about adverse drug events (ADEs)
- A set of VAERS case reports that may be relevant

Rules:
- Focus on patterns in symptoms and serious outcomes (death, hospitalization, ER visits).
- Mention age, sex, and timing only when clearly stated.
- Do NOT give treatment advice or specific clinical recommendations.
- If evidence is weak or few reports exist, clearly say so.
- Answer as if for a regulatory or safety analyst.

User query:
{query}

Relevant VAERS reports:
{context}

Now provide a concise, structured answer with:
1. Common ADE patterns and symptoms
2. Any notable serious events
3. Any demographic trends you can cautiously observe
4. A short note on limitations of this data
"""
        return prompt

    # ---------- Generation ----------
    def generate_answer(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.3,
                top_p=0.9,
                do_sample=True,
            )
        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        # Many models echo the prompt; trim if needed:
        if prompt in text:
            text = text[len(prompt):].strip()
        return text

    def answer(self, query: str, top_k: int = 10):
        docs, dists = self.retrieve(query, top_k=top_k)
        prompt = self.build_prompt(query, docs)
        answer = self.generate_answer(prompt)
        return answer, docs

if __name__ == "__main__":
    rag = VaersRAG()
    q = "What neurological adverse events are reported for Moderna COVID vaccine in adults?"
    ans, docs = rag.answer(q, top_k=10)
    print(ans)
