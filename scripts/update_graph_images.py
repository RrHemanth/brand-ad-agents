import json
from pathlib import Path

import yaml

from brandads.graph import load_graph, save_graph
from brandads.scoring import name_norm
from brandads.vlm import VLM_MODEL

print(f"{'brand':<12}{'labeled':>8}{'usable':>8}{'new depicted_in':>17}{'unmatched names':>17}")
for b in yaml.safe_load(open("evals/brands.yaml")):
    bid = b["id"]
    path = Path("data/graphs") / f"{bid}.json"
    g = load_graph(path)
    labeled = usable = new_edges = unmatched = 0

    for f in (Path("results/vlm") / VLM_MODEL / bid).glob("*.json"):
        r = json.loads(f.read_text())
        if r["id"] not in g:
            continue
        labeled += 1
        usable += r["usable_in_video"]
        g.nodes[r["id"]].update(category=r["category"], usable=r["usable_in_video"], description=r["description"])
        for name in r["products_shown"]:
            product = f"product:{bid}/{name_norm(name)}"
            if product not in g:
                unmatched += 1
            elif not g.has_edge(product, r["id"]):
                g.add_edge(product, r["id"], rel="depicted_in", source="vlm")
                new_edges += 1

    save_graph(g, path)
    print(f"{bid:<12}{labeled:>8}{usable:>8}{new_edges:>17}{unmatched:>17}")