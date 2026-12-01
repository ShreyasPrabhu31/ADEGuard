"""Central configuration for ADEGuard.

All file paths are resolved relative to the repository root, and service
settings (Neo4j, Ollama) can be overridden with environment variables or a
`.env` file in the repository root (see `.env.example`).
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = Path(os.getenv("ADEGUARD_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"

SAMPLE_CSV_PATH = RAW_DIR / "Sample_vaers_data.csv"
MERGED_PARQUET_PATH = PROCESSED_DIR / "vaers_merged.parquet"

FAISS_INDEX_PATH = INDEX_DIR / "vaers_faiss.index"
METADATA_PARQUET_PATH = INDEX_DIR / "vaers_metadata.parquet"
METADATA_PKL_PATH = INDEX_DIR / "vaers_metadata.pkl"

# --- Models ------------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("ADEGUARD_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_RAG_MODEL = os.getenv("ADEGUARD_OLLAMA_RAG_MODEL", "llama3.2:3b")
OLLAMA_AGENT_MODEL = os.getenv("ADEGUARD_OLLAMA_AGENT_MODEL", "llama3.1")
OLLAMA_CYPHER_MODEL = os.getenv("ADEGUARD_OLLAMA_CYPHER_MODEL", "llama3")

# --- Neo4j -------------------------------------------------------------------
NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "nlp_project")
NEO4J_AUTH = (NEO4J_USER, NEO4J_PASSWORD)
