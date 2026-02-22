# VAERS RAG with Unsloth

Retrieval-Augmented Generation system for VAERS data using Unsloth for efficient LLM generation.

## Project Structure

- `data/` - Raw VAERS data
- `processed/` - Processed data and indexes
  - `vaers_merged.parquet` - Merged VAERS data
  - `embeddings.npy` - Embeddings for retrieval
  - `faiss_index.bin` - FAISS index for similarity search
  - `meta.csv` - Metadata
- `app/` - Application code
  - `rag_core.py` - RAG retrieval and generation
  - `ui_streamlit.py` - Streamlit web interface
- `data_prep.py` - Data preparation script
- `build_index.py` - Index building script

## Setup

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Prepare data:
```bash
python data_prep.py
```

2. Build index:
```bash
python build_index.py
```

3. Run UI:
```bash
streamlit run app/ui_streamlit.py
```
