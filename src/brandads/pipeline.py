import json
from datetime import date
from pathlib import Path

import anthropic
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from brandads.agent_graph import AdState, make_nodes
from brandads.audio import build_voiceover
from brandads.clip_sort import classify
from brandads.extract import MODEL as EXTRACT_MODEL
from brandads.extract import extract
from brandads.graph import build_graph, load_graph, save_graph
from brandads.grounding import ground_slogan, snapshot_text
from brandads.images import filter_images
from brandads.render import render
from brandads.retrieval import PassageIndex
from brandads.scoring import name_norm
from brandads.script import build_context
from brandads.snapshot import SNAPSHOT_DIR
from brandads.templates import TEMPLATES, dedupe_picks, fill_text_scenes, match_templates
from brandads.vlm import label_image

MAX_LENGTH_RETRIES = 2
VLM_TOP_N = 25


class PipelineState(AdState, total=False):
    url: str
    mode: str
    brand_dir: str
    profile: dict
    graph_path: str
    timing: dict | None
    length_retries: int
    require_approval: bool
    approved: bool
    video: str


def make_pipeline(client: anthropic.Anthropic, checkpointer=None, tracer=None):
    write, critique, needs_revision = make_nodes(client)

    def crawl(state: dict) -> dict:
        bid = state["brand_id"]
        if (SNAPSHOT_DIR / bid).exists():
            return {"brand_dir": str(SNAPSHOT_DIR / bid)}
        from playwright.sync_api import sync_playwright

        from brandads.crawl import crawl_brand
        out = Path("data/snapshots") / date.today().isoformat() / bid
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            summary = crawl_brand(browser, {"id": bid, "url": state["url"]}, out)
            browser.close()
        if summary["pages"] <= 1 and summary["errors"]:
            raise RuntimeError(f"crawl failed: {summary['errors']}")
        return {"brand_dir": str(out)}

    def extract_profile(state: dict) -> dict:
        bid, brand_dir = state["brand_id"], Path(state["brand_dir"])
        cached = Path("results/extraction") / EXTRACT_MODEL / "full" / f"{bid}.json"
        if cached.exists():
            return {"profile": json.loads(cached.read_text())["profile"]}
        profile, _ = extract(client, {"id": bid, "name": state["name"]}, brand_dir, "full")
        guarded, _ = ground_slogan(profile.model_dump(), snapshot_text(brand_dir))
        return {"profile": guarded}

    def knowledge(state: dict) -> dict:
        bid, path = state["brand_id"], Path("data/graphs") / f"{state['brand_id']}.json"
        if path.exists():
            return {"graph_path": str(path)}
        g = build_graph(bid, Path(state["brand_dir"]), state["profile"])
        images = [{"id": n, "path": a["path"]} for n, a in g.nodes(data=True) if a["type"] == "image"]
        kept, _ = filter_images(images)
        if kept:
            for img, res in zip(kept, classify([i["path"] for i in kept])):
                img.update(res)
            kept.sort(key=lambda i: i["usable_score"], reverse=True)
            for img in kept[:VLM_TOP_N]:
                try:
                    label, _ = label_image(client, state["name"], state["profile"]["products"], img["path"])
                except Exception:
                    continue
                g.nodes[img["id"]].update(category=label.category, usable=label.usable_in_video,
                                          description=label.description)
                for name in label.products_shown:
                    product = f"product:{bid}/{name_norm(name)}"
                    if product in g:
                        g.add_edge(product, img["id"], rel="depicted_in", source="vlm")
        save_graph(g, path)
        return {"graph_path": str(path)}

    def context(state: dict) -> dict:
        g = load_graph(Path(state["graph_path"]))
        return {"ctx": build_context(g, PassageIndex.from_graph(g), state.get("brief"))}

    def voiceover(state: dict) -> dict:
        name = f"{state['brand_id']}__{state['mode']}"
        out_dir = Path("data/audio") / name
        try:
            vo = build_voiceover(state["script"], out_dir)
        except ValueError as e:
            return {"timing": None, "length_retries": state.get("length_retries", 0) + 1,
                    "feedback": [f"The voiceover is too long to speak in 15 seconds ({e}). "
                                 "Shorten it to at most 24 words and keep the key offer."]}
        (out_dir / "timing.json").write_text(json.dumps(vo, indent=2))
        return {"timing": vo, "feedback": []}

    def approve(state: dict) -> dict:
        if not state.get("require_approval"):
            return {"approved": True}
        decision = interrupt({"script": state["script"]})
        if isinstance(decision, dict) and decision.get("feedback"):
            return {"approved": False, "feedback": [decision["feedback"]]}
        return {"approved": True, "feedback": []}

    def render_video(state: dict) -> dict:
        g = load_graph(Path(state["graph_path"]))
        brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
        template_id = match_templates(brand)[0][0]
        template = next(t for t in TEMPLATES if t["id"] == template_id)
        image_paths = {n: a["path"] for n, a in g.nodes(data=True) if a["type"] == "image"}
        usable = [(n, a["description"]) for n, a in g.nodes(data=True) if a["type"] == "image" and a.get("usable")]
        script = state["script"]
        texts = [f"{s['on_screen_text']}. {s['voiceover']}" for s in script["scenes"]]
        picks = fill_text_scenes(texts, dedupe_picks(texts, [s["image_id"] for s in script["scenes"]], usable), usable)
        script = {**script, "scenes": [{**s, "image_id": p} for s, p in zip(script["scenes"], picks)]}
        out = Path("data/videos") / f"{state['brand_id']}__{state['mode']}.mp4"
        render(script, state["timing"], image_paths, template, brand["colors"], state["name"], out)
        return {"video": str(out)}

    def after_critique(state: dict) -> str:
        return "revise" if needs_revision(state) else "next"

    def after_voiceover(state: dict) -> str:
        if state.get("timing"):
            return "approve"
        return "rewrite" if state.get("length_retries", 0) <= MAX_LENGTH_RETRIES else "fail"

    g = StateGraph(PipelineState)
    for name, fn in [("crawl", crawl), ("extract", extract_profile), ("knowledge", knowledge), ("context", context),
                     ("write", write), ("critique", critique), ("voiceover", voiceover), ("approve", approve),
                     ("render", render_video)]:
        g.add_node(name, tracer.node(name, fn) if tracer else fn)
    g.add_edge(START, "crawl")
    g.add_edge("crawl", "extract")
    g.add_edge("extract", "knowledge")
    g.add_edge("knowledge", "context")
    g.add_edge("context", "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", after_critique, {"revise": "write", "next": "voiceover"})
    g.add_conditional_edges("voiceover", after_voiceover, {"approve": "approve", "rewrite": "write", "fail": END})
    g.add_conditional_edges("approve", lambda s: "render" if s.get("approved") else "rewrite",
                            {"render": "render", "rewrite": "write"})
    g.add_edge("render", END)
    return g.compile(checkpointer=checkpointer)