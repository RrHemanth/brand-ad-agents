import json
from pathlib import Path

import yaml

from brandads.extract import MODEL

for variant in ["memory", "text", "full"]:
    print(f"\n=== {variant} ===")
    for p in sorted(Path("evals/labels").glob("*.yaml")):
        label = yaml.safe_load(p.read_text())
        pred = json.loads((Path("results/extraction") / MODEL / variant / f"{p.stem}.json").read_text())["profile"]
        if (label["slogan"] or None) != (pred["slogan"] or None):
            print(f"{p.stem:<12} label: {str(label['slogan']):<35} pred: {pred['slogan']}")