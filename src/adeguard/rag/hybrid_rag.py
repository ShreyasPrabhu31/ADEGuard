"""Hybrid GraphRAG: FAISS vector search + Neo4j graph enrichment + Ollama generation."""

import os
import subprocess

import faiss
import pandas as pd
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

from adeguard.config import (
    EMBEDDING_MODEL,
    FAISS_INDEX_PATH,
    METADATA_PARQUET_PATH,
    NEO4J_AUTH,
    NEO4J_URI,
    OLLAMA_RAG_MODEL,
)

# Set tokenizer parallelism to false to avoid warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

class HybridRAG:
    def __init__(self):
        # Paths
        self.index_path = str(FAISS_INDEX_PATH)
        self.meta_path = str(METADATA_PARQUET_PATH)

        # 1. Load FAISS
        self.index = faiss.read_index(self.index_path)
        
        # 2. Load Metadata
        self.meta_df = pd.read_parquet(self.meta_path)
        
        # 3. Load Model
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        
        # 4. Connect to Neo4j (settings from adeguard.config / .env)
        self.driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
        
    def get_graph_context(self, vaers_ids):
        if not vaers_ids: return {}
        
        query = """
        MATCH (r:Report)
        WHERE r.id IN $ids
        OPTIONAL MATCH (r)-[:RECEIVED]->(v:Vaccine)-[:MADE_BY]->(m:Manufacturer)
        OPTIONAL MATCH (r)-[:HAS_SYMPTOM]->(s:Symptom)
        RETURN r.id as id, m.name as manu, collect(s.name) as symptoms
        """
        
        results = {}
        with self.driver.session() as session:
            data = session.run(query, ids=[str(i) for i in vaers_ids])
            for record in data:
                manu = record['manu'] if record['manu'] else "Unknown"
                results[record["id"]] = {
                    "manufacturer": manu,
                    "symptoms": record['symptoms']
                }
        return results

    def query(self, user_query, k=5):
        # A. Vector Search
        q_emb = self.model.encode([user_query]).astype("float32")
        faiss.normalize_L2(q_emb)
        distances, indices = self.index.search(q_emb, k)
        
        # Get Docs
        retrieved_docs = self.meta_df.iloc[indices[0]].copy()
        retrieved_docs['distance'] = distances[0] # Add score for UI
        
        # B. Graph Search
        target_ids = retrieved_docs["VAERS_ID"].astype(str).tolist()
        graph_data = self.get_graph_context(target_ids)
        
        # C. Build Context
        context_text = ""
        for idx, row in retrieved_docs.iterrows():
            vid = str(row['VAERS_ID'])
            g_info = graph_data.get(vid, {"manufacturer": "N/A", "symptoms": []})
            
            context_text += f"""
            --- REPORT {vid} ---
            [Text]: {row['doc_text']}
            [Graph Manufacturer]: {g_info['manufacturer']}
            [Graph Symptoms]: {', '.join(g_info['symptoms'])}
            \n"""
            
        # D. Generate Answer
        prompt = f"""
        User Query: {user_query}
        Analyze these reports (Text + Graph):
        {context_text}
        Provide a summary answering the query and highlighting graph patterns.
        """
        
        res = subprocess.run(["ollama", "run", OLLAMA_RAG_MODEL, prompt], capture_output=True, text=True)
        
        # RETURN EVERYTHING FOR THE UI
        return {
            "answer": res.stdout,
            "source_documents": retrieved_docs,
            "graph_context": graph_data
        }
