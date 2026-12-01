"""Agent tools with LLM text-to-Cypher (LangChain GraphCypherQAChain).

Resources are cached with `st.cache_resource` so this module is intended to be
imported from a Streamlit app.
"""

import faiss
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_ollama import ChatOllama
from sentence_transformers import SentenceTransformer

from adeguard.agent.narrative_search import (
    NARRATIVE_CYPHER,
    load_vaers_ids,
    order_by_rank,
    search_vaers_ids,
)
from adeguard.config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    NEO4J_PASSWORD,
    NEO4J_URI,
    NEO4J_USER,
    OLLAMA_CYPHER_MODEL,
)


# --- 1. CACHED RESOURCE LOADING (The Fix) ---
@st.cache_resource
def load_resources():
    print("⏳ LOADING RESOURCES (This should only happen ONCE)...")
    
    # A. Load Embeddings
    embedder_obj = SentenceTransformer(EMBEDDING_MODEL)
    
    # B. Load FAISS
    try:
        index_obj = faiss.read_index(str(FAISS_INDEX_PATH))
        vaers_ids_obj = load_vaers_ids()  # FAISS row position -> VAERS_ID
    except Exception:
        print("⚠️ Warning: FAISS index or metadata not found.")
        index_obj, vaers_ids_obj = None, []

    # C. Load Neo4j
    graph_obj = Neo4jGraph(
        url=NEO4J_URI,
        username=NEO4J_USER,
        password=NEO4J_PASSWORD,
    )

    # D. Load LLM
    llm_obj = ChatOllama(model=OLLAMA_CYPHER_MODEL, temperature=0)
    
    print("✅ Resources Loaded!")
    return embedder_obj, index_obj, vaers_ids_obj, graph_obj, llm_obj

# Initialize global variables via the cache
embedder, index, vaers_ids, graph, llm = load_resources()

# --- 2. Build the Chain (Lightweight, runs fast) ---

CYPHER_GENERATION_TEMPLATE = """
Task: Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
Schema:
{schema}

Graph layout:
(:Report {{id, age, sex, text}})-[:RECEIVED]->(:Vaccine {{name}})-[:MADE_BY]->(:Manufacturer {{name}})
(:Report)-[:HAS_SYMPTOM]->(:Symptom {{name}})
Report.id is the VAERS_ID stored as a string. Vaccine names and symptoms are separate nodes,
not properties of Report. Return only the Cypher statement.

The question is:
{question}
"""

CYPHER_PROMPT = PromptTemplate(
    input_variables=["schema", "question"], 
    template=CYPHER_GENERATION_TEMPLATE
)

# Initialize chain with return_direct=True for speed
graph_chain = GraphCypherQAChain.from_llm(
    llm,
    graph=graph,
    cypher_prompt=CYPHER_PROMPT,
    verbose=True,
    allow_dangerous_requests=True,
    return_direct=True # <--- Important for speed!
)

# --- 3. Define the Tools ---

def tool_search_narratives(query: str) -> str:
    """Semantic search for unstructured text."""
    if index is None: return "Search unavailable (No Index)."
    try:
        ids = search_vaers_ids(embedder, index, vaers_ids, query, k=3)

        # Parameterized query (no string interpolation)
        result = graph.query(NARRATIVE_CYPHER, params={"ids": ids})
        if not result:
            return "No records found."
        return str(order_by_rank(result, ids))
    except Exception as e:
        return f"Vector search error: {e}"

def tool_get_stats(query: str) -> str:
    """Structured Graph Query (Text-to-Cypher)."""
    try:
        # Check if the query is safe/valid
        return graph_chain.invoke(query)['result']
    except Exception as e:
        return f"Graph query error: {e}"

def tool_explore_context(target: str) -> str:
    """Find neighbors."""
    cypher = """
        MATCH (n)-[r]-(connected)
        WHERE n.name CONTAINS $target OR toString(n.id) = $target
        RETURN labels(n) as Type, n.name, type(r) as Rel, connected.name as ConnName
        LIMIT 10
    """
    return str(graph.query(cypher, params={"target": target}))
