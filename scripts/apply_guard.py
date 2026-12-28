import json
from pathlib import Path

from brandads.extract import MODEL
from brandads.grounding import ground_slogan, snapshot_text
from brandads.snapshot import SNAPSHOT_DIR

for variant in ["text", "full"]:
    for path in sorted((Path("results/extraction") / MODEL / variant).glob("*.json")):
        rec = json.loads(path.read_text())
        raw = rec.get("profile_raw", rec["profile"])
        guarded, dropped = ground_slogan(raw, snapshot_text(SNAPSHOT_DIR / rec["id"]))
        rec.update(profile_raw=raw, profile=guarded, slogan_dropped=dropped)
        path.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        if dropped:
            print(f"{variant:<5} {rec['id']:<12} dropped slogan: {raw['slogan']}")