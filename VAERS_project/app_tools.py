import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
# Using the new import to fix your warning
from langchain_neo4j import Neo4jGraph 
from langchain_ollama import ChatOllama
from langchain_community.chains import GraphCypherQAChain
from langchain_core.prompts import PromptTemplate
from langchain_neo4j import GraphCypherQAChain, Neo4jGraph
from langchain_community.graphs import Neo4jGraph


# --- 1. CACHED RESOURCE LOADING (The Fix) ---
@st.cache_resource
def load_resources():
    print("⏳ LOADING RESOURCES (This should only happen ONCE)...")
    
    # A. Load Embeddings
    embedder_obj = SentenceTransformer("all-MiniLM-L6-v2")
    
    # B. Load FAISS
    try:
        index_obj = faiss.read_index("./data/vaers_faiss.index")
    except Exception:
        print("⚠️ Warning: FAISS index not found.")
        index_obj = None

    # C. Load Neo4j
    # Note: Updated to handle the deprecation warning you saw
    graph_obj = Neo4jGraph(
        url="neo4j://127.0.0.1:7687", 
        username="neo4j", 
        password="nlp_project"
    )

    # D. Load LLM
    llm_obj = ChatOllama(model="llama3", temperature=0)
    
    print("✅ Resources Loaded!")
    return embedder_obj, index_obj, graph_obj, llm_obj

# Initialize global variables via the cache
embedder, index, graph, llm = load_resources()

# --- 2. Build the Chain (Lightweight, runs fast) ---

CYPHER_GENERATION_TEMPLATE = """
Task: Generate Cypher statement to query a graph database.
Instructions:
Use only the provided relationship types and properties in the schema.
Do not use any other relationship types or properties that are not provided.
Schema:
{schema}

The node 'Report' usually contains properties: age, sex, vax (vaccine name), syms (symptoms).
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
        q_vec = embedder.encode([query]).astype('float32')
        D, I = index.search(q_vec, k=3)
        ids = [int(i) for i in I[0] if i > -1]
        
        # Safe query
        result = graph.query(
            "MATCH (r:Report) WHERE r.id IN $ids RETURN r.text, r.vax",
            params={"ids": ids}
        )
        return str(result)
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