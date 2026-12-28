import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.graph import load_graph
from brandads.retrieval import PassageIndex
from brandads.script import SCRIPT_MODEL, build_context, write_script

load_dotenv()
client = anthropic.Anthropic()
out_root = Path("results/scripts") / SCRIPT_MODEL
brands = yaml.safe_load(open("evals/brands.yaml"))

jobs = []
for b in brands:
    label = yaml.safe_load(Path(f"evals/labels/{b['id']}.yaml").read_text())
    g = load_graph(Path("data/graphs") / f"{b['id']}.json")
    index = PassageIndex.from_graph(g)
    for system in ("grounded", "baseline"):
        for mode in ("nobrief", "brief"):
            out = out_root / system / f"{b['id']}__{mode}.json"
            if not out.exists():
                ctx = build_context(g, index, label["brief"] if mode == "brief" else None, grounded=system == "grounded")
                jobs.append((b, system, mode, ctx, out))
print(f"{len(jobs)} scripts to write")


def run(job):
    b, system, mode, ctx, out = job
    script, errors, usage = write_script(client, b["name"], ctx)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"id": b["id"], "system": system, "mode": mode, "query": ctx["query"],
                               "passages": ctx["passages"], "errors": errors, **usage,
                               "script": script.model_dump() if script else None}, indent=2, ensure_ascii=False))
    return f"{system:<9} {b['id']:<12} {mode:<8} attempts {usage['attempts']}  errors {len(errors)}"


with ThreadPoolExecutor(max_workers=4) as pool:
    futures = {pool.submit(run, j): j for j in jobs}
    for f in as_completed(futures):
        try:
            print(f.result())
        except Exception as e:
            j = futures[f]
            print(f"failed {j[1]} {j[0]['id']} {j[2]}: {type(e).__name__}: {str(e)[:120]}")