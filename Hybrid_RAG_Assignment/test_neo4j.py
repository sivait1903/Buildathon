import truststore; truststore.inject_into_ssl()
from dotenv import load_dotenv; 
load_dotenv(override=True)
import os
from neo4j import GraphDatabase
d = GraphDatabase.driver(os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
d.verify_connectivity()
with d.session(database=os.getenv("NEO4J_DATABASE")) as s:
    print(s.run("RETURN 1 AS ok").single()["ok"])
print("Aura connected") 