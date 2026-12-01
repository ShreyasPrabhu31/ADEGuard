# ADEGuard: Hybrid Knowledge Graph RAG for Adverse Drug Events

ADEGuard is a **hybrid GraphRAG** system for exploring adverse drug event (ADE) reports from the
**VAERS** (Vaccine Adverse Event Reporting System) dataset run by the FDA and CDC. It combines:

- **Semantic vector search**: MiniLM sentence embeddings in a **FAISS** index, used to find reports whose narratives match a question.
- **A knowledge graph**: **Neo4j** links reports, vaccines, manufacturers and symptoms, so retrieved reports gain structured context.
- **Local LLM generation**: **Ollama** (Llama 3.x) writes grounded summaries from both sources. Everything runs on your own machine.
- **A guardrailed agent**: a LangChain tool-calling agent picks between narrative search, graph statistics and graph exploration. Its system prompt enforces "correlation ≠ causation", no medical advice, and a mandatory disclaimer.

> ⚠️ **Disclaimer:** VAERS is a passive reporting system. Reports are unverified, under-reported and
> **do not establish causality**. ADEGuard is a research and educational tool, not medical advice.

---

## Architecture

```mermaid
flowchart LR
    Q[User question] --> E[MiniLM embedding]
    E --> F[(FAISS index<br/>7,830 reports)]
    F -->|top-k reports + VAERS_IDs| G[(Neo4j knowledge graph)]
    G -->|manufacturer + symptom links| C[Context builder]
    F -->|report text| C
    C --> L[Ollama LLM<br/>llama3.2:3b]
    L --> UI[Streamlit UI<br/>answer · reports · network graph]
```

**Knowledge graph schema**

```
(:Report {id, age, sex, text}) -[:RECEIVED]->    (:Vaccine {name}) -[:MADE_BY]-> (:Manufacturer {name})
(:Report)                      -[:HAS_SYMPTOM]-> (:Symptom {name})
```

---

## Repository structure

```
ADEGuard/
├── apps/                          # Streamlit front-ends
│   ├── hybrid_graphrag_app.py     # ⭐ Main app: FAISS + Neo4j + Ollama, with graph visualization
│   └── vector_rag_app.py          # Vector-only RAG baseline (FAISS + Ollama)
├── src/adeguard/                  # Reusable Python package
│   ├── config.py                  # Paths, model names, Neo4j settings (env-overridable)
│   ├── rag/
│   │   ├── hybrid_rag.py          # HybridRAG: vector search → graph enrichment → generation
│   │   ├── ollama_rag.py          # OllamaRAG: vector search → generation
│   │   └── faiss_retriever.py     # Standalone FAISS retriever (no LLM)
│   └── agent/
│       ├── agent.py               # Guardrailed tool-calling agent (LangChain + Ollama)
│       ├── tools.py               # Agent tools: narrative search, keyword-routed stats, graph context
│       └── cypher_tools.py        # Alternative tools with LLM text-to-Cypher (GraphCypherQAChain)
├── scripts/                       # Data pipeline and utilities
│   ├── prepare_data.py            # Build doc_text per report → data/processed/vaers_merged.parquet
│   ├── build_faiss_index.py       # Embed reports → data/index/vaers_faiss.index + metadata
│   ├── build_knowledge_graph.py   # Load reports into Neo4j
│   └── check_neo4j_connection.py  # Neo4j connection check and node counts
├── data/
│   ├── raw/Sample_vaers_data.csv  # VAERS sample (7,830 reports, merged DATA + VAX + SYMPTOMS)
│   ├── processed/                 # Intermediate parquet files
│   └── index/                     # Pre-built FAISS index + metadata (ready to use)
├── legacy/unsloth_rag/            # Early prototype: Unsloth + BioMistral-7B (kept for reference)
├── .env.example                   # Template for Neo4j / model settings
├── pyproject.toml
└── requirements.txt
```

---

## Getting started

### Prerequisites

| Component | Purpose | Install |
|-----------|---------|---------|
| Python ≥ 3.10 | Runtime | [python.org](https://www.python.org/) |
| [Ollama](https://ollama.com/) | Local LLM inference | `brew install ollama` or the installer |
| [Neo4j](https://neo4j.com/download/) 5.x | Knowledge graph | Neo4j Desktop or Docker (below) |

### 1. Install

```bash
git clone https://github.com/ShreyasPrabhu31/ADEGuard.git
cd ADEGuard
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .            # makes the `adeguard` package importable from apps/ and scripts/
```

### 2. Configure

```bash
cp .env.example .env        # then set NEO4J_PASSWORD (and URI/user if they differ)
```

### 3. Start the services

```bash
# LLMs
ollama pull llama3.2:3b     # used by the RAG apps
ollama pull llama3.1        # used by the tool-calling agent

# Neo4j (Docker alternative to Neo4j Desktop)
docker run -d --name adeguard-neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_neo4j_password neo4j:5
```

### 4. Build the knowledge graph

The FAISS index in `data/index/` is already built. Only the Neo4j graph needs to be loaded:

```bash
python scripts/check_neo4j_connection.py
python scripts/build_knowledge_graph.py
```

### 5. Run the app

```bash
streamlit run apps/hybrid_graphrag_app.py
```

The UI has three tabs:

1. **AI Analysis**: an LLM summary, plus the top linked symptoms and manufacturers.
2. **Retrieved Reports**: each report's narrative, its relevance score and its graph-derived context.
3. **Network Visualization**: a Graphviz map of reports → manufacturers and symptoms.

Example questions:

- *What are the common symptoms reported for Pfizer vaccines?*
- *Summarize myocarditis cases after COVID-19 mRNA vaccination.*
- *What neurological adverse events are reported for Moderna in adults?*

---

## Other entry points

```bash
# Vector-only RAG baseline (no Neo4j needed)
streamlit run apps/vector_rag_app.py

# Vector-only RAG from the command line
python -m adeguard.rag.ollama_rag

# Guardrailed tool-calling agent (runs two demo queries)
python -m adeguard.agent.agent
```

Use the package from Python:

```python
from adeguard.rag.hybrid_rag import HybridRAG

rag = HybridRAG()
result = rag.query("What symptoms are linked to Moderna reports?", k=5)
print(result["answer"])
result["source_documents"]   # pandas DataFrame of retrieved reports
result["graph_context"]      # {vaers_id: {"manufacturer": ..., "symptoms": [...]}}
```

---

## Rebuilding the data from scratch

1. Download VAERS data from the [VAERS data sets page](https://vaers.hhs.gov/data/datasets.html). Join `VAERSDATA`, `VAERSVAX` and `VAERSSYMPTOMS` on `VAERS_ID` so that the result has the columns in `data/raw/Sample_vaers_data.csv`:
   `VAERS_ID, YEAR, AGE_YRS, SEX, VAX_TYPE, VAX_NAME, VAX_MANU, SYMPTOM_TEXT, SYMPTOMS_STRUCT, SYMPTOM1, HOSPITAL, L_THREAT, DIED, DISABLE`
   `SYMPTOMS_STRUCT` holds the MedDRA symptom terms separated by `;`.
2. Run the pipeline:

   ```bash
   python scripts/prepare_data.py --input data/raw/Sample_vaers_data.csv   # optional: parquet with doc_text
   python scripts/build_faiss_index.py                                     # embeddings + FAISS index
   python scripts/build_knowledge_graph.py                                 # Neo4j graph
   ```

Embedding uses `sentence-transformers/all-MiniLM-L6-v2` (384-dim). Vectors are L2-normalized and stored
in an `IndexFlatIP`, so the search score is cosine similarity. Apple-silicon `mps` is used when available.

---

## Configuration

All settings are in [`src/adeguard/config.py`](src/adeguard/config.py). Override them with environment
variables or a `.env` file:

| Variable | Default | Description |
|----------|---------|-------------|
| `NEO4J_URI` | `neo4j://127.0.0.1:7687` | Neo4j connection URI |
| `NEO4J_USER` / `NEO4J_PASSWORD` | `neo4j` / — | Neo4j credentials |
| `ADEGUARD_DATA_DIR` | `./data` | Root of `raw/`, `processed/`, `index/` |
| `ADEGUARD_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model (must match the index) |
| `ADEGUARD_OLLAMA_RAG_MODEL` | `llama3.2:3b` | Generator for the RAG apps |
| `ADEGUARD_OLLAMA_AGENT_MODEL` | `llama3.1` | Tool-calling agent model |
| `ADEGUARD_OLLAMA_CYPHER_MODEL` | `llama3` | Text-to-Cypher model (`cypher_tools.py`) |

---

## Tech stack

FAISS · Sentence-Transformers · Neo4j · LangChain (`langchain-ollama`, `langchain-neo4j`) · Ollama (Llama 3.x) ·
Streamlit · Graphviz · pandas / PyArrow

## Limitations

- VAERS reports are self-reported and unverified. Counts reflect **reporting**, not incidence or risk.
- The bundled dataset is a 7,830-report sample, not the full VAERS database.
- The agent's `tool_get_stats` routes keywords to fixed Cypher queries; `cypher_tools.py` is the more flexible text-to-Cypher variant.
- Small local LLMs can still make mistakes. Always check answers against the retrieved reports shown in the UI.

## Data source

VAERS is co-managed by the U.S. FDA and CDC: <https://vaers.hhs.gov/>. Use of the data is subject to
the VAERS [data use guidance](https://vaers.hhs.gov/data/dataguide.html).
