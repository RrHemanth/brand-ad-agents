import json
import sys
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.graph import load_graph
from brandads.retrieval import PassageIndex
from brandads.script import SCRIPT_MODEL, build_context, write_script

bid = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "nobrief"  # "nobrief" or "brief"

load_dotenv()
brand = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}[bid]
label = yaml.safe_load(Path(f"evals/labels/{bid}.yaml").read_text())
g = load_graph(Path("data/graphs") / f"{bid}.json")
ctx = build_context(g, PassageIndex.from_graph(g), label["brief"] if mode == "brief" else None)

script, errors, usage = write_script(anthropic.Anthropic(), brand["name"], ctx)

out = Path("results/scripts") / SCRIPT_MODEL / f"{bid}__{mode}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"id": bid, "mode": mode, "query": ctx["query"], "errors": errors, **usage,
                           "script": script.model_dump() if script else None}, indent=2, ensure_ascii=False))

print(f"focus query: {ctx['query']}\n")
if script:
    for n, s in enumerate(script.scenes, 1):
        print(f"scene {n} ({s.seconds}s)  image: {s.image_id}")
        print(f"   on screen: {s.on_screen_text}")
        print(f"   voiceover: {s.voiceover}")
        for c in s.claims:
            print(f"   claim: {c.text}  <- {c.source}")
    print(f"CTA: {script.cta}")
print(f"\nerrors: {errors or 'none'}   attempts: {usage['attempts']}   tokens in/out: {usage['input_tokens']}/{usage['output_tokens']}")