"""Check that Neo4j is reachable and print node counts per label.

Usage:
    python scripts/check_neo4j_connection.py
"""

from neo4j import GraphDatabase

from adeguard.config import NEO4J_AUTH, NEO4J_URI

URI = NEO4J_URI
AUTH = NEO4J_AUTH

def test_connection():
    try:
        # Attempt to connect
        driver = GraphDatabase.driver(URI, auth=AUTH)
        driver.verify_connectivity()
        print("✅ SUCCESS! Connected to Neo4j.")
        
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
