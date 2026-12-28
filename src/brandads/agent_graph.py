import json
from typing import TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph

from brandads.audio import word_overlap
from brandads.claim_judge import check_brief, check_claims
from brandads.script import MAX_WORDS, write_script
from brandads.snapshot import SNAPSHOT_DIR, load_text

MAX_REVISIONS = 2
MIN_WORDS = 22


class AdState(TypedDict, total=False):
    brand_id: str
    name: str
    brief: str | None
    ctx: dict
    script: dict | None
    feedback: list[str]
    revisions: int
    history: list[dict]


def make_nodes(client: anthropic.Anthropic):
    def write(state: dict) -> dict:
        note = ""
        if state.get("feedback") and state.get("script"):
            note = ("\n\nYour previous draft:\n" + json.dumps(state["script"], ensure_ascii=False)
                    + "\n\nRevise it to fix these problems, and keep everything else that works:\n- "
                    + "\n- ".join(state["feedback"]))
        script, errors, usage = write_script(client, state["name"], state["ctx"], revision_note=note)
        return {
            "script": script.model_dump() if script else None,
            "revisions": state.get("revisions", 0) + (1 if note else 0),
            "history": state.get("history", []) + [{"step": "write", "revision": bool(note),
                                                    "rule_errors": errors, **usage}],
        }

    def critique(state: dict) -> dict:
        s = state["script"]
        if s is None:
            fb = ["The draft broke the format rules. Write a complete script that follows every rule."]
            return {"feedback": fb, "history": state["history"] + [
                {"step": "critique", "feedback": fb, "input_tokens": 0, "output_tokens": 0}]}

        fb, tokens_in, tokens_out = [], 0, 0
        words = sum(len(sc["voiceover"].split()) for sc in s["scenes"])
        if words < MIN_WORDS:
            fb.append(f"The voiceover is only {words} words. Use {MIN_WORDS}-{MAX_WORDS} words so the ad doesn't feel empty.")
        if word_overlap(s["cta"], s["scenes"][-1]["voiceover"]) > 0.5:
            fb.append("The last scene repeats the CTA, which is spoken separately on the end card. "
                      "Make the last scene say something else.")

        claims, u = check_claims(client, state["name"], s, load_text(SNAPSHOT_DIR / state["brand_id"]))
        tokens_in, tokens_out = tokens_in + u["input_tokens"], tokens_out + u["output_tokens"]
        unsupported = [c.claim for c in claims.claims if c.verdict == "unsupported"]
        fb += [f"Not supported by the website, so remove it or change it to what the site says: {c}" for c in unsupported]

        missing = []
        if state.get("brief"):
            gaps, u = check_brief(client, state["brief"], state["ctx"]["passages"], s)
            tokens_in, tokens_out = tokens_in + u["input_tokens"], tokens_out + u["output_tokens"]
            missing = gaps.missing
            fb += [f"The brief calls for this, but the ad leaves it out: {m}" for m in missing]

        return {"feedback": fb, "history": state["history"] + [{
            "step": "critique", "words": words, "unsupported": unsupported, "missing": missing, "feedback": fb,
            "input_tokens": tokens_in, "output_tokens": tokens_out}]}

    def needs_revision(state: dict) -> bool:
        return bool(state["feedback"]) and state.get("revisions", 0) < MAX_REVISIONS

    return write, critique, needs_revision


def make_graph(client: anthropic.Anthropic):
    write, critique, needs_revision = make_nodes(client)
    g = StateGraph(AdState)
    g.add_node("write", write)
    g.add_node("critique", critique)
    g.add_edge(START, "write")
    g.add_edge("write", "critique")
    g.add_conditional_edges("critique", lambda s: "revise" if needs_revision(s) else "done",
                            {"revise": "write", "done": END})
    return g.compile()