"""Agent tools (keyword-routed Cypher) used by `adeguard.agent.agent`."""

import faiss
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from adeguard.agent.narrative_search import (
    NARRATIVE_CYPHER,
    load_vaers_ids,
    order_by_rank,
    search_vaers_ids,
)
from adeguard.config import EMBEDDING_MODEL, FAISS_INDEX_PATH, NEO4J_AUTH, NEO4J_URI

# --- Setup Global Connections (Loaded Once) ---
# (In production, you'd handle these with a proper config manager)
try:
    print("Loading resources for Tools...")
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    vaers_ids = load_vaers_ids()  # FAISS row position -> VAERS_ID
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
except Exception as e:
    print(f"⚠️ Warning: Could not load DBs. Tools will fail. {e}")

# --- Tool 1: Vector Search (Semantic) ---
def tool_search_narratives(query: str) -> str:
    """
    Useful for descriptive questions like 'What happened to patients?' or 'Describe cases of myocarditis'.
    Returns actual text narratives from reports.
    """
    print(f"   🛠️ TOOL CALLED: Vector Search for '{query}'")
    try:
        ids = search_vaers_ids(embedder, index, vaers_ids, query, k=5)  # Get top 5

        # Fetch report details and linked vaccines/symptoms from Neo4j
        with driver.session() as session:
            res = session.run(NARRATIVE_CYPHER, ids=ids)
            records = [r.data() for r in res]

        if not records:
            return "No records found."
        return str(order_by_rank(records, ids))
    except Exception as e:
        return f"Error in vector search: {e}"

# --- Tool 2: Graph Stats (Structural) ---
def tool_get_stats(query: str) -> str:
    """
    Useful for counting, statistics, or aggregation questions. 
    E.g. 'How many reports?', 'Count by manufacturer', 'Top 5 symptoms'.
    """
    print(f"   🛠️ TOOL CALLED: Stats for '{query}'")
    # NOTE: In a real app, you would use an LLM here to write the Cypher.
    # For this prototype, we will map simple keywords to Cypher queries.
    query_lower = query.lower()
    cypher = ""
    
    if "count" in query_lower or "how many" in query_lower:
        cypher = "MATCH (r:Report) RETURN count(r) as Total_Reports"
    elif "manufacturer" in query_lower:
        cypher = "MATCH (v:Vaccine) RETURN v.name, count(v) as Count ORDER BY Count DESC LIMIT 5"
    elif "symptom" in query_lower:
        cypher = "MATCH (r:Report)-[:HAS_SYMPTOM]->(s:Symptom) RETURN s.name, count(r) as Count ORDER BY Count DESC LIMIT 5"
    else:
        return "I can only calculate counts, manufacturers, or top symptoms right now."

    with driver.session() as session:
        res = session.run(cypher)
        return str([r.data() for r in res])

# --- Tool 3: Graph Context (Deep Dive) ---
def tool_explore_context(target: str) -> str:
    """
    Useful when asking about specific batches, lots, or symptom connections.
    E.g. 'What else is related to Lot ABC?', 'Common co-occurring symptoms'.
    """
    print(f"   🛠️ TOOL CALLED: Context for '{target}'")
    with driver.session() as session:
        # Simple 1-hop traversal
        cypher = """
            MATCH (n)-[r]-(connected)
            WHERE n.name CONTAINS $target OR toString(n.id) = $target
            RETURN labels(n) as Type, n.name, type(r) as Rel, labels(connected) as ConnType, connected.name as ConnName
            LIMIT 10
        """
        res = session.run(cypher, target=target)
        data = [r.data() for r in res]
        if not data:
            return "No specific connections found in the graph."
        return str(data)
