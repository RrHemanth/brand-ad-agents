from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml
from mcp.server.fastmcp import FastMCP

from brandads.graph import load_graph
from brandads.retrieval import PassageIndex, embedder
from brandads.scoring import name_norm

ROOT = Path(__file__).resolve().parents[2]  # project folder, so paths work from any working directory
mcp = FastMCP("brand-knowledge")


@lru_cache(maxsize=None)
def brands() -> dict:
    return {b["id"]: b for b in yaml.safe_load((ROOT / "evals/brands.yaml").read_text())}


@lru_cache(maxsize=None)
def graph(brand_id: str):
    path = ROOT / "data/graphs" / f"{brand_id}.json"
    if not path.exists():
        raise ValueError(f"unknown brand '{brand_id}'. Call list_brands first.")
    return load_graph(path)


@lru_cache(maxsize=None)
def passage_index(brand_id: str) -> PassageIndex:
    return PassageIndex.from_graph(graph(brand_id))


@lru_cache(maxsize=None)
def image_index(brand_id: str):
    g = graph(brand_id)
    items = [(n, a) for n, a in g.nodes(data=True) if a["type"] == "image" and a.get("description")]
    vecs = embedder().encode([a["description"] for _, a in items], normalize_embeddings=True) if items else None
    return items, vecs


def image_info(node: str, a: dict) -> dict:
    return {"id": node, "description": a.get("description"), "category": a.get("category"),
            "usable": a.get("usable"), "path": str(ROOT / a["path"]), "page": a.get("page")}


@mcp.tool()
def list_brands() -> list[dict]:
    """List the brands in the knowledge base (id, name, website)."""
    return [{"id": b["id"], "name": b["name"], "url": b["url"]} for b in brands().values()
            if (ROOT / "data/graphs" / f"{b['id']}.json").exists()]


@mcp.tool()
def get_brand_profile(brand_id: str) -> dict:
    """Brand identity and current campaign: summary, tone, colors, slogan, homepage feature, featured products."""
    g = graph(brand_id)
    brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
    products = [a["name"] for _, a in g.nodes(data=True) if a["type"] == "product"]
    return {"id": brand_id, "name": brands()[brand_id]["name"], **{k: v for k, v in brand.items() if k != "type"},
            "products": products}

MIN_PASSAGE_CHARS = 30  # skip menu labels like "Treats"

@mcp.tool()
def search_passages(brand_id: str, query: str, k: int = 5) -> list[dict]:
    """Find the website passages most relevant to a query (hybrid keyword + semantic search)."""
    g = graph(brand_id)
    hits = passage_index(brand_id).hybrid(query, k * 4)
    hits = [pid for pid in hits if len(g.nodes[pid]["text"]) >= MIN_PASSAGE_CHARS][:k]
    return [{"id": pid, "page": g.nodes[pid]["page"], "text": g.nodes[pid]["text"]} for pid in hits]


@mcp.tool()
def find_images(brand_id: str, query: str, k: int = 5, usable_only: bool = True) -> list[dict]:
    """Find images from the brand's site whose description matches the query."""
    items, vecs = image_index(brand_id)
    if not items:
        return []
    scores = vecs @ embedder().encode([query], normalize_embeddings=True)[0]
    ranked = [items[i] for i in np.argsort(-scores) if not usable_only or items[i][1].get("usable")]
    return [image_info(n, a) for n, a in ranked[:k]]


@mcp.tool()
def get_product(brand_id: str, product: str) -> dict:
    """Everything the knowledge graph links to a product: passages that mention it and images that show it."""
    g = graph(brand_id)
    key = name_norm(product)
    matches = [n for n, a in g.nodes(data=True) if a["type"] == "product" and key in name_norm(a["name"])]
    if not matches:
        known = [a["name"] for _, a in g.nodes(data=True) if a["type"] == "product"]
        return {"error": f"no product matching '{product}'", "known_products": known}
    node = matches[0]
    out = {"product": g.nodes[node]["name"], "passages": [], "images": []}
    for m in g.successors(node):
        rel = g.edges[node, m]["rel"]
        if rel == "mentioned_in":
            out["passages"].append({"id": m, "text": g.nodes[m]["text"]})
        elif rel == "depicted_in":
            out["images"].append(image_info(m, g.nodes[m]))
    return out


if __name__ == "__main__":
    mcp.run()  # stdio transport: the client starts this process and talks over stdin/stdout