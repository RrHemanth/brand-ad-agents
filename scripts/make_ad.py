import argparse
import re
import time
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from brandads.pipeline import make_pipeline
from brandads.tracing import TracedClient, Tracer

ap = argparse.ArgumentParser()
ap.add_argument("--brand", help="brand id from evals/brands.yaml")
ap.add_argument("--url", help="any website (for a new brand)")
ap.add_argument("--name", help="brand name (with --url)")
ap.add_argument("--brief", help="optional brief text")
ap.add_argument("--label-brief", action="store_true", help="use the brief from evals/labels")
ap.add_argument("--approve", action="store_true", help="pause for human approval before rendering")
ap.add_argument("--resume", help="resume a run by its id")
args = ap.parse_args()

load_dotenv()
Path("data").mkdir(exist_ok=True)
tracer = Tracer()
client = TracedClient(anthropic.Anthropic(), tracer)

with SqliteSaver.from_conn_string("data/checkpoints.db") as saver:
    app = make_pipeline(client, checkpointer=saver, tracer=tracer)

    if args.resume:
        run_id, initial = args.resume, None
    else:
        if args.brand:
            with open("evals/brands.yaml") as f:
                b = {x["id"]: x for x in yaml.safe_load(f)}[args.brand]
            bid, name, url = b["id"], b["name"], b["url"]
        else:
            name, url = args.name, args.url
            bid = re.sub(r"[^a-z0-9]+", "", name.lower())
        brief = args.brief
        if args.label_brief:
            brief = yaml.safe_load(Path(f"evals/labels/{bid}.yaml").read_text())["brief"]
        mode = "brief" if brief else "nobrief"
        run_id = f"{bid}__{mode}__{int(time.time())}"
        initial = {"brand_id": bid, "name": name, "url": url, "brief": brief, "mode": mode,
                   "require_approval": args.approve}
    config = {"configurable": {"thread_id": run_id}}
    print(f"run id: {run_id}  (resume with --resume {run_id})")

    def run(inp):
        for update in app.stream(inp, config, stream_mode="updates"):
            for node, value in update.items():
                if node == "__interrupt__":
                    return value[0].value
                print(f"  done: {node}")
        return None

    started = time.perf_counter()
    pending = run(initial)
    while pending is not None:
        print("\nSCRIPT FOR APPROVAL")
        for n, s in enumerate(pending["script"]["scenes"], 1):
            print(f"  {n}. [{s['on_screen_text']}] {s['voiceover']}")
        print(f"  CTA: {pending['script']['cta']}")
        answer = input("\nApprove? Press Enter or y, or type feedback for the writer: ").strip()
        resume = {"approved": True} if answer.lower() in ("", "y", "yes") else {"feedback": answer}
        pending = run(Command(resume=resume))

    final = app.get_state(config).values
    print(f"\nvideo: {final['video']}" if final.get("video") else "\nno video (script could not be made to fit)")
    print(f"wall-clock: {time.perf_counter() - started:.1f}s")
    tracer.print_summary()
    tracer.save(Path("results/traces") / f"{run_id}.json")