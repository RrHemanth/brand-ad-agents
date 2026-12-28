import json
from collections import Counter
from pathlib import Path

import yaml

from brandads.extract import MODEL
from brandads.graph import build_graph, save_graph
from brandads.snapshot import SNAPSHOT_DIR

print(f"{'brand':<12}{'pages':>6}{'passages':>9}{'images':>7}{'products':>9}  products not linked to any passage")
for b in yaml.safe_load(open("evals/brands.yaml")):
    bid = b["id"]
    profile = json.loads((Path("results/extraction") / MODEL / "full" / f"{bid}.json").read_text())["profile"]
    g = build_graph(bid, SNAPSHOT_DIR / bid, profile)
    save_graph(g, Path("data/graphs") / f"{bid}.json")

    types = Counter(a["type"] for _, a in g.nodes(data=True))
    unlinked = [a["name"] for n, a in g.nodes(data=True)
                if a["type"] == "product" and not any(g.edges[n, m]["rel"] == "mentioned_in" for m in g.successors(n))]
    print(f"{bid:<12}{types['page']:>6}{types['passage']:>9}{types['image']:>7}{types['product']:>9}  {unlinked or ''}")