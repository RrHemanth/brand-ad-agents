import json
from pathlib import Path

import networkx as nx

from brandads.scoring import name_norm
from brandads.snapshot import page_dirs

MAX_CHUNK_CHARS = 500


def chunk_blocks(blocks: list[dict], max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    chunks, current = [], ""
    for b in blocks:
        starts_section = b["tag"] in ("h1", "h2", "h3")
        if current and (starts_section or len(current) + len(b["text"]) + 1 > max_chars):
            chunks.append(current)
            current = ""
        current = f"{current} {b['text']}".strip()
    if current:
        chunks.append(current)
    return chunks


def build_graph(brand_id: str, brand_dir: Path, profile: dict) -> nx.DiGraph:
    g = nx.DiGraph()
    brand = f"brand:{brand_id}"
    g.add_node(brand, type="brand", **{k: profile[k] for k in ("summary", "slogan", "colors", "tone", "homepage_feature")})

    for d in page_dirs(brand_dir):
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        page = f"page:{brand_id}/{d.name}"
        g.add_node(page, type="page", url=meta["final_url"], title=meta["title"])
        g.add_edge(brand, page, rel="has_page")

        for i, text in enumerate(chunk_blocks(json.loads((d / "text.json").read_text()))):
            passage = f"passage:{brand_id}/{d.name}/{i}"
            g.add_node(passage, type="passage", text=text, page=d.name)
            g.add_edge(page, passage, rel="contains")

        for img in json.loads((d / "images.json").read_text()):
            image = f"image:{brand_id}/{d.name}/{img['file']}"
            g.add_node(image, type="image", path=str(d / "images" / img["file"]), alt=img["alt"],
                       width=img["width"], height=img["height"], top=img["top"], page=d.name)
            g.add_edge(page, image, rel="shows")

    passages = [(n, name_norm(a["text"])) for n, a in g.nodes(data=True) if a["type"] == "passage"]
    images = [(n, name_norm(a["alt"])) for n, a in g.nodes(data=True) if a["type"] == "image" and a["alt"]]

    for name in profile["products"]:
        key = name_norm(name)
        product = f"product:{brand_id}/{key}"
        g.add_node(product, type="product", name=name)
        g.add_edge(brand, product, rel="sells")
        for n, text in passages:
            if key in text:
                g.add_edge(product, n, rel="mentioned_in")
        for n, alt in images:
            if key in alt:
                g.add_edge(product, n, rel="depicted_in")
    return g


def save_graph(g: nx.DiGraph, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nx.node_link_data(g, edges="edges"), ensure_ascii=False))


def load_graph(path: Path) -> nx.DiGraph:
    return nx.node_link_graph(json.loads(path.read_text()), edges="edges")