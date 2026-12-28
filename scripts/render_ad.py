import json
import sys
from pathlib import Path

import yaml

from brandads.graph import load_graph
from brandads.render import render
from brandads.script import SCRIPT_MODEL
from brandads.templates import TEMPLATES, dedupe_picks, fill_text_scenes, match_templates

args = [a for a in sys.argv[1:] if not a.startswith("--")]
force = "--force" in sys.argv
names = args or ["starbucks__nobrief"]
brands = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}

for name in names:
    timing_path = Path("data/audio") / name / "timing.json"
    out_path = Path("data/videos") / f"{name}.mp4"
    if not timing_path.exists():
        print(f"{name}: skipped (no finished voiceover; script too long?)")
        continue
    if out_path.exists() and not force:
        print(f"{name}: already rendered")
        continue

    bid = name.split("__")[0]
    rec = json.loads((Path("results/scripts") / SCRIPT_MODEL / "grounded" / f"{name}.json").read_text())
    timing = json.loads(timing_path.read_text())
    g = load_graph(Path("data/graphs") / f"{bid}.json")
    brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
    template_id = match_templates(brand)[0][0]
    template = next(t for t in TEMPLATES if t["id"] == template_id)
    image_paths = {n: a["path"] for n, a in g.nodes(data=True) if a["type"] == "image"}
    usable = [(n, a["description"]) for n, a in g.nodes(data=True) if a["type"] == "image" and a.get("usable")]

    script = rec["script"]
    texts = [f"{s['on_screen_text']}. {s['voiceover']}" for s in script["scenes"]]
    picks = dedupe_picks(texts, [s["image_id"] for s in script["scenes"]], usable)
    picks = fill_text_scenes(texts, picks, usable)
    script = {**script, "scenes": [{**s, "image_id": p} for s, p in zip(script["scenes"], picks)]}

    out = render(script, timing, image_paths, template, brand["colors"], brands[bid]["name"], out_path)
    print(f"{name}: template {template_id} -> {out}")