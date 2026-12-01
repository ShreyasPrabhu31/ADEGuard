"""Step 3 - Build the Neo4j knowledge graph.

Graph schema:
    (:Report {id, age, sex, text})-[:RECEIVED]->(:Vaccine {name})-[:MADE_BY]->(:Manufacturer {name})
    (:Report)-[:HAS_SYMPTOM]->(:Symptom {name})

Neo4j connection settings come from NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD
(see .env.example).

Usage:
    python scripts/build_knowledge_graph.py
"""

import os

import pandas as pd
from neo4j import GraphDatabase
from tqdm import tqdm

from adeguard.config import NEO4J_AUTH, NEO4J_URI, SAMPLE_CSV_PATH

CSV_PATH = str(SAMPLE_CSV_PATH)

def build_graph():
    if not os.path.exists(CSV_PATH):
        print(f"❌ Error: File not found at {CSV_PATH}")
        return

    print(f"Loading data from {CSV_PATH}...")
    df = pd.read_csv(CSV_PATH, low_memory=False)
    
    # Ensure VAERS_ID is string (critical for matching!)
    df['VAERS_ID'] = df['VAERS_ID'].astype(str)
    
    driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)
    
    try:
        driver.verify_connectivity()
        print("✅ Connected to Neo4j.")
    except Exception as e:
        print(f"❌ Connection Failed: {e}")
        return

    # --- THE FIXED QUERY ---
    # Removed "IN TRANSACTIONS" which caused the error.
    # We rely on Python to handle the batching instead.
    ingest_query = """
    UNWIND $rows AS row
    
    // 1. Create Report Node
    MERGE (r:Report {id: row.VAERS_ID})
    SET r.age = row.AGE_YRS, 
        r.sex = row.SEX, 
        r.text = row.SYMPTOM_TEXT

    // 2. Create Vaccine & Link
    MERGE (v:Vaccine {name: COALESCE(row.VAX_NAME, 'Unknown')})
    MERGE (r)-[:RECEIVED]->(v)
    
    // 3. Create Manufacturer & Link
    MERGE (m:Manufacturer {name: COALESCE(row.VAX_MANU, 'Unknown')})
    MERGE (v)-[:MADE_BY]->(m)

    // 4. Create Symptoms (Using a subquery WITHOUT 'IN TRANSACTIONS')
    WITH r, row
    CALL {
        WITH r, row
        UNWIND split(toString(row.SYMPTOMS_STRUCT), ';') AS sym
        WITH r, trim(sym) AS clean_sym
        WHERE size(clean_sym) > 0
        MERGE (s:Symptom {name: clean_sym})
        MERGE (r)-[:HAS_SYMPTOM]->(s)
    }
    """

    print(f"🚀 Ingesting {len(df)} records...")
    
    # Batch processing
    batch_size = 1000
    records = df.to_dict('records')
    
    with driver.session() as session:
        for i in tqdm(range(0, len(records), batch_size)):
            batch = records[i : i + batch_size]
            # execute_write is safer for write operations
            session.execute_write(lambda tx: tx.run(ingest_query, rows=batch))
            
    print("✅ Graph successfully populated!")
    driver.close()

if __name__ == "__main__":
    build_graph()
