import os
from collections import defaultdict
from pathlib import Path

import yaml
from dotenv import load_dotenv
from neo4j import GraphDatabase

from brandads.graph import load_graph

LABELS = {"brand": "Brand", "page": "Page", "passage": "Passage", "image": "Image", "product": "Product"}
RELS = {"has_page": "HAS_PAGE", "contains": "CONTAINS", "shows": "SHOWS", "sells": "SELLS",
        "mentioned_in": "MENTIONED_IN", "depicted_in": "DEPICTED_IN"}


def clean(attrs: dict) -> dict:
    """Neo4j properties must be plain values or lists, never None or nested dicts."""
    return {k: v for k, v in attrs.items() if k != "type" and v is not None and not isinstance(v, dict)}


load_dotenv()
driver = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))

with driver.session() as s:
    s.run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE")
    for b in yaml.safe_load(open("evals/brands.yaml")):
        bid = b["id"]
        g = load_graph(Path("data/graphs") / f"{bid}.json")

        nodes = defaultdict(list)
        for n, a in g.nodes(data=True):
            nodes[a["type"]].append({"id": n, "brand": bid, **clean(a)})
        for t, rows in nodes.items():
            s.run(f"UNWIND $rows AS r MERGE (n:Entity {{id: r.id}}) SET n += r, n:{LABELS[t]}", rows=rows)

        edges = defaultdict(list)
        for u, v, a in g.edges(data=True):
            edges[a["rel"]].append({"u": u, "v": v, "source": a.get("source", "text")})
        for rel, rows in edges.items():
            s.run(f"UNWIND $rows AS r MATCH (a:Entity {{id: r.u}}), (b:Entity {{id: r.v}}) "
                  f"MERGE (a)-[e:{RELS[rel]}]->(b) SET e.source = r.source", rows=rows)

        print(f"{bid:<12} nodes {g.number_of_nodes():>5}   edges {g.number_of_edges():>5}")

    total = s.run("MATCH (n:Entity) RETURN count(n) AS n").single()["n"]
    rels = s.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"]
    print(f"\nNeo4j now holds {total} nodes and {rels} relationships")
driver.close()