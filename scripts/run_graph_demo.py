import sys
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.agent_graph import make_graph
from brandads.graph import load_graph
from brandads.retrieval import PassageIndex
from brandads.script import build_context

bid = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "brief"

load_dotenv()
client = anthropic.Anthropic()
brand = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}[bid]
brief = yaml.safe_load(Path(f"evals/labels/{bid}.yaml").read_text())["brief"] if mode == "brief" else None
g = load_graph(Path("data/graphs") / f"{bid}.json")
ctx = build_context(g, PassageIndex.from_graph(g), brief)

app = make_graph(client)
final = app.invoke({"brand_id": bid, "name": brand["name"], "brief": brief, "ctx": ctx})

for h in final["history"]:
    if h["step"] == "write":
        print(f"WRITE  {'(revision)' if h['revision'] else '(first draft)'}  tokens {h['input_tokens']}/{h['output_tokens']}")
    else:
        print(f"CRITIQUE  {len(h['feedback'])} problem(s)")
        for f in h["feedback"]:
            print(f"   - {f}")
print("\nFINAL SCRIPT")
for n, s in enumerate(final["script"]["scenes"], 1):
    print(f"  {n}. {s['voiceover']}")
print(f"  CTA: {final['script']['cta']}")