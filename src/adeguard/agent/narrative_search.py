"""Shared helpers for the agents' narrative-search tool.

The FAISS index returns *row positions*. They are mapped to VAERS_IDs through the
metadata parquet written alongside the index (same row order). The VAERS_IDs are
then used to look up `(:Report {id})` nodes, whose ids are stored as strings by
`scripts/build_knowledge_graph.py`.
"""

from typing import List

import faiss
import pandas as pd

from adeguard.config import METADATA_PARQUET_PATH

# Report details plus the vaccine and symptom nodes linked to each report.
NARRATIVE_CYPHER = """
MATCH (r:Report) WHERE r.id IN $ids
OPTIONAL MATCH (r)-[:RECEIVED]->(v:Vaccine)
OPTIONAL MATCH (r)-[:HAS_SYMPTOM]->(s:Symptom)
RETURN r.id AS vaers_id,
       r.age AS age,
       r.sex AS sex,
       collect(DISTINCT v.name) AS vaccines,
       collect(DISTINCT s.name) AS symptoms,
       r.text AS narrative
"""


def load_vaers_ids() -> List[str]:
    """VAERS_ID for every FAISS row, as strings, in index order."""
    meta = pd.read_parquet(METADATA_PARQUET_PATH, columns=["VAERS_ID"])
    return meta["VAERS_ID"].astype(str).tolist()


def search_vaers_ids(embedder, index, vaers_ids: List[str], query: str, k: int) -> List[str]:
    """Top-k VAERS_IDs for `query`, best match first."""
    q_vec = embedder.encode([query]).astype("float32")
    faiss.normalize_L2(q_vec)  # the index stores L2-normalized vectors (cosine similarity)
    _, idx = index.search(q_vec, k)
    return [vaers_ids[i] for i in idx[0] if i > -1]


def order_by_rank(records: List[dict], ranked_ids: List[str]) -> List[dict]:
    """Return graph records in the same order as the vector-search ranking."""
    rank = {vid: i for i, vid in enumerate(ranked_ids)}
    return sorted(records, key=lambda r: rank.get(r.get("vaers_id"), len(rank)))
