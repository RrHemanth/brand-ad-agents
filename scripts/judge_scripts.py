import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.claim_judge import CLAIM_JUDGE_MODEL, JUDGE_SUFFIX, check_claims
from brandads.grounding import in_text, snapshot_text
from brandads.script import SCRIPT_MODEL
from brandads.snapshot import SNAPSHOT_DIR, load_text

systems = set(sys.argv[1:])  # e.g. graph grounded; empty = all
load_dotenv()
client = anthropic.Anthropic()
brands = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}
src_root = Path("results/scripts") / SCRIPT_MODEL
out_root = Path("results/script_judge") / (SCRIPT_MODEL + JUDGE_SUFFIX)

jobs = [p for p in sorted(src_root.glob("*/*.json"))
        if (not systems or p.parent.name in systems) and not (out_root / p.parent.name / p.name).exists()]
print(f"judge: {CLAIM_JUDGE_MODEL}   {len(jobs)} scripts to judge")


def run(path: Path) -> str:
    rec = json.loads(path.read_text())
    if rec["script"] is None:
        return f"skip {path.name} (no valid script)"
    bid = rec["id"]
    check, usage = check_claims(client, brands[bid]["name"], rec["script"], load_text(SNAPSHOT_DIR / bid))
    page_text = snapshot_text(SNAPSHOT_DIR / bid)
    claims = [{**c.model_dump(), "quote_found": bool(c.evidence) and in_text(c.evidence, page_text)}
              for c in check.claims]
    out = out_root / path.parent.name / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"id": bid, "system": rec["system"], "mode": rec["mode"], "judge": CLAIM_JUDGE_MODEL,
                               **usage, "claims": claims}, indent=2, ensure_ascii=False))
    bad = sum(c["verdict"] == "unsupported" for c in claims)
    return f"{rec['system']:<9} {bid:<12} {rec['mode']:<8} claims {len(claims):>2}  unsupported {bad}"


with ThreadPoolExecutor(max_workers=4) as pool:
    futures = {pool.submit(run, p): p for p in jobs}
    for f in as_completed(futures):
        try:
            print(f.result())
        except Exception as e:
            print(f"failed {futures[f].name}: {type(e).__name__}: {str(e)[:120]}")