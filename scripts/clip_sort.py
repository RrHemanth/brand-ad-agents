import json
from collections import Counter
from pathlib import Path

import yaml

from brandads.clip_sort import CATEGORIES, classify

TOP_N = 25

totals = Counter()
print(f"{'brand':<12}{'images':>7}  " + "".join(f"{c:>13}" for c in CATEGORIES) + f"{'sent to VLM':>13}")
for b in yaml.safe_load(open("evals/brands.yaml")):
    path = Path("data/images") / f"{b['id']}.json"
    images = json.loads(path.read_text())
    for img, res in zip(images, classify([i["path"] for i in images])):
        img.update(res)
    images.sort(key=lambda i: i["usable_score"], reverse=True)
    for rank, img in enumerate(images):
        img["to_vlm"] = rank < TOP_N
    path.write_text(json.dumps(images, indent=2))

    counts = Counter(i["clip_label"] for i in images)
    totals.update(counts)
    print(f"{b['id']:<12}{len(images):>7}  " + "".join(f"{counts[c]:>13}" for c in CATEGORIES)
          + f"{min(TOP_N, len(images)):>13}")
print(f"{'TOTAL':<12}{sum(totals.values()):>7}  " + "".join(f"{totals[c]:>13}" for c in CATEGORIES))