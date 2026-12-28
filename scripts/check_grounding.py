import sys
from pathlib import Path

import yaml

from brandads.grounding import grounded_items, missing_items, snapshot_text
from brandads.snapshot import SNAPSHOT_DIR

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "evals/drafts")

for path in sorted(folder.glob("*.yaml")):
    label = yaml.safe_load(path.read_text())
    items = grounded_items(label)
    missing = missing_items(label, snapshot_text(SNAPSHOT_DIR / label["id"]))
    status = f"{len(items) - len(missing)}/{len(items)} found"
    print(f"{label['id']:<12} {status}" + (f"   NOT IN TEXT: {missing}" if missing else ""))