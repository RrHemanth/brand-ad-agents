import anthropic
import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from brandads.retrieval import PassageIndex

SCRIPT_MODEL = "claude-haiku-5-5"
AD_SECONDS = 15
MAX_WORDS = 30          # measured: Piper speaks ~2.55 words/s and there is ~11.4 s of speaking room
MAX_SCREEN_WORDS = 8


class Claim(BaseModel):
    text: str = Field(description="A factual statement in this scene (product, price, offer, date, availability).")
    source: str = Field(description="Id of the passage that supports it, e.g. 'passage:starbucks/home/4'.")


class Scene(BaseModel):
    seconds: int = Field(description="Rough length of the scene in whole seconds (final timing is set from the voiceover).")
    image_id: str | None = Field(description="Id of a usable image from the list, or null for a text-only scene on brand colors.")
    on_screen_text: str = Field(description=f"Short text shown on screen, at most {MAX_SCREEN_WORDS} words. "
                                            "Should complement the voiceover, not repeat it word for word.")
    voiceover: str = Field(description="What the narrator says during this scene.")
    claims: list[Claim] = Field(description="Every factual claim in this scene's text or voiceover, each with its source "
                                            "passage. Empty if the scene makes no factual claim.")


class AdScript(BaseModel):
    focus: str = Field(description="What this ad promotes, in a few words.")
    scenes: list[Scene] = Field(description="3-5 scenes.")
    cta: str = Field(description="Closing call to action, at most 6 words.")


GROUNDED_RULES = """- Use only facts from the passages below. Every factual claim (product names, prices, offers, dates, availability)
  must be listed in that scene's claims, with the id of the passage that supports it."""

BASELINE_RULES = """- No website content is provided. List any factual claims in each scene's claims with source "none"."""

PROMPT = """Write a {seconds}-second connected-TV ad for {name}.
Focus: {focus}

Brand
- summary: {summary}
- tone: {tone}
- slogan: {slogan}

Rules
{source_rules}
- 3-5 scenes. Scene lengths must add up to exactly {seconds} seconds.
- Total voiceover: at most {max_words} words. On-screen text: at most {max_screen} words per scene.
- Write clean spoken copy: fix typos or missing spaces from the source text (e.g. "withreal" -> "with real"),
  and write symbols the way a narrator says them (e.g. "15%" -> "15 percent", "&" -> "and").
- image_id must be one of the image ids below, or null for a text-only scene.
- Match the brand's tone.

Passages
{passages}

Usable images
{images}

Call the save_script tool."""

TOOL = {"name": "save_script", "description": "Save the ad script.", "input_schema": AdScript.model_json_schema()}


def build_context(g: nx.DiGraph, index: PassageIndex, brief: str | None, grounded: bool = True,
                  k: int = 8, max_images: int = 25) -> dict:
    brand = next(a for _, a in g.nodes(data=True) if a["type"] == "brand")
    query = brief or brand["homepage_feature"]
    passages = [(pid, g.nodes[pid]["text"]) for pid in index.hybrid(query, k)] if grounded else []
    images = [(n, a["description"]) for n, a in g.nodes(data=True)
              if a["type"] == "image" and a.get("usable")][:max_images]
    return {"brand": brand, "brief": brief, "query": query, "grounded": grounded,
            "passages": passages, "images": images}


def check_script(script: AdScript, ctx: dict) -> list[str]:
    errors = []
    total = sum(s.seconds for s in script.scenes)
    if total != AD_SECONDS:
        errors.append(f"scene lengths add up to {total}s; they must add up to exactly {AD_SECONDS}s")
    if not 3 <= len(script.scenes) <= 5:
        errors.append(f"{len(script.scenes)} scenes; use 3-5")
    words = sum(len(s.voiceover.split()) for s in script.scenes)
    if words > MAX_WORDS:
        errors.append(f"voiceover has {words} words; at most {MAX_WORDS}")
    image_ids = {i for i, _ in ctx["images"]}
    passage_ids = {p for p, _ in ctx["passages"]}
    for n, s in enumerate(script.scenes, 1):
        if len(s.on_screen_text.split()) > MAX_SCREEN_WORDS:
            errors.append(f"scene {n}: on-screen text has {len(s.on_screen_text.split())} words; at most {MAX_SCREEN_WORDS}")
        if s.image_id and s.image_id not in image_ids:
            errors.append(f"scene {n}: image_id {s.image_id} is not in the usable image list")
        if ctx.get("grounded", True):
            for c in s.claims:
                if c.source not in passage_ids:
                    errors.append(f"scene {n}: claim '{c.text}' cites {c.source}, which is not one of the passages")
    return errors


def anthropic_call(client: anthropic.Anthropic, messages: list[dict]):
    msg = client.messages.create(model=SCRIPT_MODEL, max_tokens=16000, tools=[TOOL], messages=messages)
    if msg.stop_reason == "max_tokens":
        raise ValueError("script writer: output hit max_tokens (truncated)")
    return msg


def write_script(client: anthropic.Anthropic, name: str, ctx: dict, max_attempts: int = 3, revision_note: str = ""):
    b = ctx["brand"]
    focus = f"the brief: {ctx['brief']}" if ctx["brief"] else f"what the homepage promotes: {b['homepage_feature']}"
    prompt = PROMPT.format(
        seconds=AD_SECONDS, name=name, focus=focus, max_words=MAX_WORDS, max_screen=MAX_SCREEN_WORDS,
        summary=b["summary"], tone=", ".join(b["tone"]), slogan=b["slogan"] or "none",
        source_rules=GROUNDED_RULES if ctx["grounded"] else BASELINE_RULES,
        passages="\n".join(f"[{pid}] {text}" for pid, text in ctx["passages"]) or "none provided",
        images="\n".join(f"[{iid}] {desc}" for iid, desc in ctx["images"]) or "none (use text-only scenes)",
    )
    prompt += revision_note
    messages = [{"role": "user", "content": prompt}]
    usage = {"input_tokens": 0, "output_tokens": 0, "attempts": 0}

    for attempt in range(1, max_attempts + 1):
        msg = anthropic_call(client, messages)
        usage["input_tokens"] += msg.usage.input_tokens
        usage["output_tokens"] += msg.usage.output_tokens
        usage["attempts"] = attempt
        call = next((blk for blk in msg.content if blk.type == "tool_use"), None)
        if call is None:
            raise ValueError("model replied without calling save_script")
        try:
            script = AdScript.model_validate(call.input)
            errors = check_script(script, ctx)
        except ValidationError as e:
            script, errors = None, [str(e)]
        if not errors or attempt == max_attempts:
            return script, errors, usage
        messages += [
            {"role": "assistant", "content": [blk.model_dump(exclude_none=True) for blk in msg.content]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "is_error": True,
                                          "content": "Fix these problems and call save_script again:\n- "
                                                     + "\n- ".join(errors)}]},
        ]