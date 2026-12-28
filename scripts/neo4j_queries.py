import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

QUERIES = {
    "Starbucks products that have a usable image, with how many passages mention them": """
        MATCH (:Brand {id: 'brand:starbucks'})-[:SELLS]->(p:Product)-[:DEPICTED_IN]->(i:Image {usable: true})
        OPTIONAL MATCH (p)-[:MENTIONED_IN]->(t:Passage)
        RETURN p.name AS product, count(DISTINCT i) AS usable_images, count(DISTINCT t) AS passages
        ORDER BY usable_images DESC""",
    "Usable images per brand (which brands are image-poor?)": """
        MATCH (b:Brand)-[:HAS_PAGE]->(:Page)-[:SHOWS]->(i:Image)
        RETURN b.id AS brand, count(CASE WHEN i.usable THEN 1 END) AS usable, count(i) AS total
        ORDER BY usable""",
    "Featured products with no image at all (an ad would need text-only scenes)": """
        MATCH (b:Brand)-[:SELLS]->(p:Product)
        WHERE NOT (p)-[:DEPICTED_IN]->(:Image)
        RETURN b.id AS brand, collect(p.name) AS products_without_images
        ORDER BY size(products_without_images) DESC""",
}

load_dotenv()
driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
with driver.session() as s:
    for title, q in QUERIES.items():
        print(f"\n=== {title}")
        for row in s.run(q):
            print("  ", dict(row))
driver.close()