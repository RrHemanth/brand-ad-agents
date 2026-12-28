from pathlib import Path

import anthropic
from pydantic import ValidationError

from brandads.schemas import SLOGAN_RULE, BrandProfile
from brandads.snapshot import SNAPSHOT_DATE, load_text, palette, screenshot_b64

MODEL = "claude-haiku-5-5"
VARIANTS = ("memory", "text", "full")

SNAPSHOT_PROMPT = """Extract a brand profile for {name} from this snapshot of its website.{image_note}

Rules:
- Use only what is in the snapshot below, not your own knowledge of the brand.
- products: 3-6 products featured on the site, names copied exactly from the page text.
- slogan: {slogan_rule} It must appear in the page text.
- colors: 2-3 brand identity colors chosen from the measured palette (exact hex). Skip seasonal and photo colors.
- homepage_feature: what the first main section of the homepage promotes.

Call the save_profile tool with the profile.

Measured palette (hex, share of page):
{palette}

Page text:
{text}
"""

MEMORY_PROMPT = """Fill in a brand profile for {name} as its website would look on {date}, using only what you already know.
You are not given any website content.
slogan: {slogan_rule}
Call the save_profile tool with the profile."""

RETRY_PROMPT = "Invalid profile: {error}\nCall save_profile again with every field filled in."

TOOL = {
    "name": "save_profile",
    "description": "Save the extracted brand profile.",
    "input_schema": BrandProfile.model_json_schema(),
}


def build_content(brand: dict, brand_dir: Path, variant: str) -> list[dict]:
    if variant == "memory":
        text = MEMORY_PROMPT.format(name=brand["name"], date=SNAPSHOT_DATE, slogan_rule=SLOGAN_RULE)
        return [{"type": "text", "text": text}]

    shot = brand_dir / "home" / "screenshot.png"
    prompt = SNAPSHOT_PROMPT.format(
        name=brand["name"],
        image_note=" The attached image is the top of its homepage." if variant == "full" else "",
        slogan_rule=SLOGAN_RULE,
        palette="\n".join(f"{h}  {s:.1%}" for h, s in palette(shot)),
        text=load_text(brand_dir),
    )
    content = [{"type": "text", "text": prompt}]
    if variant == "full":
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": screenshot_b64(shot)}}
        content.insert(0, image)
    return content


def extract(client: anthropic.Anthropic, brand: dict, brand_dir: Path, variant: str,
            model: str = MODEL, max_attempts: int = 2):
    messages = [{"role": "user", "content": build_content(brand, brand_dir, variant)}]
    usage = {"input_tokens": 0, "output_tokens": 0, "attempts": 0}

    for attempt in range(1, max_attempts + 1):
        msg = client.messages.create(model=model, max_tokens=4000, tools=[TOOL], messages=messages)
        if msg.stop_reason == "max_tokens":
            raise ValueError("output hit max_tokens (truncated)")
        usage["input_tokens"] += msg.usage.input_tokens
        usage["output_tokens"] += msg.usage.output_tokens
        usage["attempts"] = attempt

        call = next((block for block in msg.content if block.type == "tool_use"), None)
        if call is None:
            raise ValueError("model replied without calling save_profile")
        try:
            return BrandProfile.model_validate(call.input), usage
        except ValidationError as e:
            if attempt == max_attempts:
                raise
            messages += [
                {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in msg.content]},
                {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": call.id, "is_error": True,
                    "content": RETRY_PROMPT.format(error=e),
                }]},
            ]