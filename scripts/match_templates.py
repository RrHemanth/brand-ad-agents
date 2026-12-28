from pathlib import Path

import yaml

from brandads.graph import load_graph
from brandads.templates import match_templates

for b in yaml.safe_load(open("evals/brands.yaml")):
    g = load_graph(Path("data/graphs") / f"{b['id']}.json")
    brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
    ranked = match_templates(brand)
    top = "   ".join(f"{t} {s:.2f}" for t, s in ranked[:3])
    print(f"{b['id']:<12} tone: {', '.join(brand['tone']):<45} → {top}")