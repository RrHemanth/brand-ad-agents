import json
from pathlib import Path

import yaml

from brandads.extract import MODEL
from brandads.scoring import names_match

total = covered = 0
for p in sorted(Path("evals/labels").glob("*.yaml")):
    label = yaml.safe_load(p.read_text())
    products = json.loads((Path("results/extraction") / MODEL / "full" / f"{p.stem}.json").read_text())["profile"]["products"]
    hits = [i for i in label["brief_should_mention"] if any(names_match(i, prod) for prod in products)]
    total += len(label["brief_should_mention"])
    covered += len(hits)
    print(f"{p.stem:<12} {len(hits)}/{len(label['brief_should_mention'])} brief items are graph products")
print(f"\noverall: {covered}/{total} = {covered / total:.0%}")