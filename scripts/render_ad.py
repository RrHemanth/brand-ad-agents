import json
import sys
from pathlib import Path

import yaml

from brandads.graph import load_graph
from brandads.render import render
from brandads.script import SCRIPT_MODEL
from brandads.templates import TEMPLATES, dedupe_picks, match_templates

names = sys.argv[1:] or ["starbucks__nobrief"]
brands = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}

for name in names:
    bid = name.split("__")[0]
    rec = json.loads((Path("results/scripts") / SCRIPT_MODEL / "grounded" / f"{name}.json").read_text())
    timing = json.loads((Path("data/audio") / name / "timing.json").read_text())
    g = load_graph(Path("data/graphs") / f"{bid}.json")
    brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
    template_id = match_templates(brand)[0][0]
    template = next(t for t in TEMPLATES if t["id"] == template_id)
    image_paths = {n: a["path"] for n, a in g.nodes(data=True) if a["type"] == "image"}
    usable = [(n, a["description"]) for n, a in g.nodes(data=True) if a["type"] == "image" and a.get("usable")]

    script = rec["script"]
    texts = [f"{s['on_screen_text']}. {s['voiceover']}" for s in script["scenes"]]
    picks = dedupe_picks(texts, [s["image_id"] for s in script["scenes"]], usable)
    script = {**script, "scenes": [{**s, "image_id": p} for s, p in zip(script["scenes"], picks)]}

    out = render(script, timing, image_paths, template, brand["colors"], brands[bid]["name"],
                 Path("data/videos") / f"{name}.mp4")
    print(f"{name}: template {template_id} -> {out}")