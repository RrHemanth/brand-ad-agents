from pathlib import Path

import yaml

SNAPSHOT_DATE = "2026-12-27"

TEMPLATE = """id: {id}
snapshot_date: {date}

# identity (stable)
summary:
slogan: null
colors: []
tone: []

# campaign content (what the snapshot shows)
products: []
homepage_feature:

# the "with brief" test case
brief:
brief_should_mention: []
"""

out_dir = Path("evals/labels")
out_dir.mkdir(parents=True, exist_ok=True)

for b in yaml.safe_load(open("evals/brands.yaml")):
    path = out_dir / f"{b['id']}.yaml"
    if path.exists():
        print(f"skip {path} (already exists)")
        continue
    path.write_text(TEMPLATE.format(id=b["id"], date=SNAPSHOT_DATE))
    print(f"created {path}")