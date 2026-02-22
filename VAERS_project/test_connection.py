from neo4j import GraphDatabase

# --- SETTINGS ---
URI = "neo4j://127.0.0.1:7687"
# REPLACE 'your_password_here' with the actual password you set in Neo4j Desktop
AUTH = ("neo4j", "nlp_project") 

def test_connection():
    try:
        # Attempt to connect
        driver = GraphDatabase.driver(URI, auth=AUTH)
        driver.verify_connectivity()
        print("✅ SUCCESS! VS Code is connected to Neo4j.")
        
        # Check if your manually created nodes are there
        records, summary, keys = driver.execute_query(
            "MATCH (n) RETURN labels(n) as label, count(n) as count",
            database_="neo4j",
        )
        print("\nCurrent Database Stats:")
        for r in records:
            print(f"- {r['label'][0]}: {r['count']} nodes")
            
        driver.close()
        
    except Exception as e:
        print(f"❌ CONNECTION FAILED: {e}")
        print("Tip: Check if the database is 'Started' in Neo4j Desktop.")

if __name__ == "__main__":
    test_connection()