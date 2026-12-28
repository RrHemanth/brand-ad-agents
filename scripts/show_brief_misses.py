import json
from pathlib import Path

import yaml

from brandads.claim_judge import ad_text
from brandads.scoring import name_norm
from brandads.script import SCRIPT_MODEL

for p in sorted((Path("results/scripts") / SCRIPT_MODEL / "grounded").glob("*__brief.json")):
    rec = json.loads(p.read_text())
    if not rec["script"]:
        continue
    label = yaml.safe_load(Path(f"evals/labels/{rec['id']}.yaml").read_text())
    text = ad_text(rec["script"])
    missing = [i for i in label["brief_should_mention"] if name_norm(i) not in name_norm(text)]
    if missing:
        print(f"\n=== {rec['id']}  (brief: {label['brief']})")
        print(f"missing: {missing}")
        print(text)