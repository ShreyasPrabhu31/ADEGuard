"""LEGACY: builds `processed/meta.csv` + `processed/faiss_index.bin` for the Unsloth prototype.

Reads data/processed/vaers_merged.parquet (from scripts/prepare_data.py).
"""

import pandas as pd
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModel
import faiss

# -------- Paths --------
BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "processed"
PROCESSED_DIR.mkdir(exist_ok=True)

PARQUET_PATH = BASE_DIR.parents[1] / "data" / "processed" / "vaers_merged.parquet"
META_PATH    = PROCESSED_DIR / "meta.csv"
FAISS_PATH   = PROCESSED_DIR / "faiss_index.bin"

# -------- Model (transformers only, CPU) --------
DEVICE = "cpu"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = (token_embeddings * input_mask_expanded).sum(dim=1)
    sum_mask = input_mask_expanded.sum(dim=1).clamp(min=1e-9)
    return sum_embeddings / sum_mask


def main():
    print(f"Loading parquet from {PARQUET_PATH}")
    df = pd.read_parquet(PARQUET_PATH)
    assert "doc_text" in df.columns, "parquet must have a 'doc_text' column"

    # You can keep all columns or subset; here we keep some useful ones
    meta_cols = [c for c in ["VAERS_ID", "VAX_NAME", "SYMPTOM1", "SYMPTOM_TEXT", "doc_text"] if c in df.columns]
    meta = df[meta_cols].reset_index(drop=True)
    meta.to_csv(META_PATH, index=False)
    print(f"Saved meta to {META_PATH} with shape {meta.shape}")

    texts = meta["doc_text"].tolist()
    print(f"Building embeddings for {len(texts):,} documents on {DEVICE}...")

    batch_size = 32
    emb_list = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(DEVICE)

            outputs = model(**enc)
            batch_emb = mean_pooling(outputs, enc["attention_mask"])
            emb_list.append(batch_emb.cpu())

            if (i // batch_size) % 50 == 0:
                print(f"  processed {min(i + batch_size, len(texts)):,}/{len(texts):,}")

    embeddings = torch.cat(emb_list, dim=0).numpy()
    print("Embeddings shape:", embeddings.shape)

    # Build FAISS index (L2)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss.write_index(index, str(FAISS_PATH))

    print(f"FAISS index saved to {FAISS_PATH}")


if __name__ == "__main__":
    main()
