import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.agent_graph import make_graph
from brandads.graph import load_graph
from brandads.retrieval import PassageIndex
from brandads.script import SCRIPT_MODEL, build_context

load_dotenv()
client = anthropic.Anthropic()
app = make_graph(client)
out_root = Path("results/scripts") / SCRIPT_MODEL / "graph"
out_root.mkdir(parents=True, exist_ok=True)

jobs = []
for b in yaml.safe_load(open("evals/brands.yaml")):
    label = yaml.safe_load(Path(f"evals/labels/{b['id']}.yaml").read_text())
    g = load_graph(Path("data/graphs") / f"{b['id']}.json")
    index = PassageIndex.from_graph(g)
    for mode in ("nobrief", "brief"):
        out = out_root / f"{b['id']}__{mode}.json"
        if not out.exists():
            brief = label["brief"] if mode == "brief" else None
            jobs.append((b, mode, brief, build_context(g, index, brief), out))
print(f"{len(jobs)} ads to run through the graph")


def run(job) -> str:
    b, mode, brief, ctx, out = job
    final = app.invoke({"brand_id": b["id"], "name": b["name"], "brief": brief, "ctx": ctx})
    hist = final["history"]
    last_write = next(h for h in reversed(hist) if h["step"] == "write")
    remaining = hist[-1].get("feedback", [])
    out.write_text(json.dumps({
        "id": b["id"], "system": "graph", "mode": mode, "query": ctx["query"], "passages": ctx["passages"],
        "errors": last_write["rule_errors"], "attempts": 1 if final.get("revisions", 0) == 0 else 2,
        "revisions": final.get("revisions", 0), "unresolved_feedback": remaining,
        "input_tokens": sum(h["input_tokens"] for h in hist), "output_tokens": sum(h["output_tokens"] for h in hist),
        "history": hist, "script": final["script"],
    }, indent=2, ensure_ascii=False))
    return f"{b['id']:<12} {mode:<8} revisions {final.get('revisions', 0)}  unresolved {len(remaining)}"


with ThreadPoolExecutor(max_workers=3) as pool:
    futures = {pool.submit(run, j): j for j in jobs}
    for f in as_completed(futures):
        try:
            print(f.result())
        except Exception as e:
            j = futures[f]
            print(f"failed {j[0]['id']} {j[1]}: {type(e).__name__}: {str(e)[:120]}")