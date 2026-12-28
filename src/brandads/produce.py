from pathlib import Path

from brandads.audio import build_voiceover
from brandads.graph import load_graph
from brandads.render import render
from brandads.templates import TEMPLATES, dedupe_picks, fill_text_scenes, match_templates


def produce(brand_id: str, brand_name: str, script: dict, out_video: Path, audio_dir: Path,
            template_id: str | None = None) -> str:
    """Script -> voiceover -> 15-second video. Returns the template id used."""
    g = load_graph(Path("data/graphs") / f"{brand_id}.json")
    brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
    template_id = template_id or match_templates(brand)[0][0]
    template = next(t for t in TEMPLATES if t["id"] == template_id)

    timing = build_voiceover(script, audio_dir)
    image_paths = {n: a["path"] for n, a in g.nodes(data=True) if a["type"] == "image"}
    usable = [(n, a["description"]) for n, a in g.nodes(data=True) if a["type"] == "image" and a.get("usable")]
    texts = [f"{s['on_screen_text']}. {s['voiceover']}" for s in script["scenes"]]
    picks = fill_text_scenes(texts, dedupe_picks(texts, [s["image_id"] for s in script["scenes"]], usable), usable)
    script = {**script, "scenes": [{**s, "image_id": p} for s, p in zip(script["scenes"], picks)]}

    render(script, timing, image_paths, template, brand["colors"], brand_name, out_video)
    return template_id