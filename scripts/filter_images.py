import json
from pathlib import Path

import yaml

from brandads.graph import load_graph
from brandads.images import filter_images

STAGES = ["total", "readable", "big_enough", "shape_ok", "unique"]
out_dir = Path("data/images")
out_dir.mkdir(parents=True, exist_ok=True)

totals = dict.fromkeys(STAGES, 0)
print(f"{'brand':<12}" + "".join(f"{s:>11}" for s in STAGES))
for b in yaml.safe_load(open("evals/brands.yaml")):
    g = load_graph(Path("data/graphs") / f"{b['id']}.json")
    images = [{"id": n, "path": a["path"], "alt": a["alt"], "top": a["top"], "page": a["page"]}
              for n, a in g.nodes(data=True) if a["type"] == "image"]
    kept, counts = filter_images(images)
    (out_dir / f"{b['id']}.json").write_text(json.dumps(kept, indent=2))
    for s in STAGES:
        totals[s] += counts[s]
    print(f"{b['id']:<12}" + "".join(f"{counts[s]:>11}" for s in STAGES))
print(f"{'TOTAL':<12}" + "".join(f"{totals[s]:>11}" for s in STAGES))