import pandas as pd
from neo4j import GraphDatabase
from tqdm import tqdm
import os

# --- PATHS ---
# Make sure this points to your actual CSV file
CSV_PATH = "/Users/madhumithagannavaram/Documents/VAERS_project/data/Sample_vaers_data.csv"

# --- NEO4J CONFIG ---
NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_AUTH = ("neo4j", "nlp_project") # <--- ⚠️ UPDATE WITH YOUR PASSWORD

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