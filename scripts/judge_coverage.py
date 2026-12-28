import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.claim_judge import check_coverage
from brandads.script import SCRIPT_MODEL

load_dotenv()
client = anthropic.Anthropic()
src = Path("results/scripts") / SCRIPT_MODEL
out_root = Path("results/coverage_judge") / SCRIPT_MODEL

jobs = [p for p in sorted(src.glob("*/*__brief.json")) if not (out_root / p.parent.name / p.name).exists()]


def run(path: Path) -> str:
    rec = json.loads(path.read_text())
    if not rec["script"]:
        return f"skip {path.name}"
    items = yaml.safe_load(Path(f"evals/labels/{rec['id']}.yaml").read_text())["brief_should_mention"]
    cov, usage = check_coverage(client, rec["script"], items)
    out = out_root / path.parent.name / path.name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"id": rec["id"], "system": rec["system"], **usage,
                               "items": [i.model_dump() for i in cov.items]}, indent=2, ensure_ascii=False))
    return f"{rec['system']:<9} {rec['id']:<12} covered {sum(i.covered for i in cov.items)}/{len(items)}"


with ThreadPoolExecutor(max_workers=4) as pool:
    for f in as_completed([pool.submit(run, p) for p in jobs]):
        try:
            print(f.result())
        except Exception as e:
            print(f"failed: {type(e).__name__}: {str(e)[:120]}")