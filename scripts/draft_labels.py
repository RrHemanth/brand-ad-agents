import sys
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.grounding import missing_items, snapshot_text
from brandads.schemas import BrandLabel
from brandads.snapshot import SNAPSHOT_DATE, SNAPSHOT_DIR, load_text, palette, screenshot_b64

MODEL = "claude-sonnet-5-5"
OUT = Path("evals/drafts")
EXAMPLE = Path("evals/labels/starbucks.yaml").read_text()
MAX_ATTEMPTS = 2

PROMPT = """You are drafting an answer key that a human will check, used to evaluate a brand-understanding system.
The attached image is the top of the brand's homepage. Below are the measured color palette and the text of 5 crawled pages.

Rules:
- Use ONLY what is in this snapshot. Do not add anything from your own knowledge of the brand.
- products: 3-6 products featured in the snapshot. Copy each name exactly as it appears in the page text.
- homepage_feature: what the first main section of the homepage promotes.
- slogan: only if a slogan or tagline appears in the page text, copied exactly. Otherwise null.
- colors: 2-3 brand identity colors, chosen from the measured palette (exact hex). Skip seasonal campaign colors and colors from photos.
- tone: 2-4 adjectives.
- brief: a focus different from homepage_feature that the snapshot text can support.
- brief_should_mention: 2-3 short items (a product name, offer or number, at most 8 words each), each copied exactly from the page text. No paraphrasing.

Call the save_label tool with the label.

Example of a finished label for a different brand:
{example}

Brand id: {id}
Snapshot date: {date}

Measured palette (hex, share of page):
{palette}

Page text:
{text}
"""

FIX_PROMPT = (
    "These items do not appear word-for-word in the page text: {missing}. "
    "Replace each one with wording copied exactly from the page text, or remove it. "
    "Call save_label again with the full corrected label."
)

TOOL = {
    "name": "save_label",
    "description": "Save the drafted brand label.",
    "input_schema": BrandLabel.model_json_schema(),
}


def draft(client: anthropic.Anthropic, bid: str, brand_dir: Path):
    shot = brand_dir / "home" / "screenshot.png"
    prompt = PROMPT.format(
        example=EXAMPLE, id=bid, date=SNAPSHOT_DATE,
        palette="\n".join(f"{h}  {s:.1%}" for h, s in palette(shot)),
        text=load_text(brand_dir),
    )
    messages = [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": screenshot_b64(shot)}},
        {"type": "text", "text": prompt},
    ]}]
    page_text = snapshot_text(brand_dir)
    tokens_in = tokens_out = 0

    for attempt in range(1, MAX_ATTEMPTS + 1):
        msg = client.messages.create(model=MODEL, max_tokens=1500, tools=[TOOL], messages=messages)
        tokens_in += msg.usage.input_tokens
        tokens_out += msg.usage.output_tokens

        call = next((block for block in msg.content if block.type == "tool_use"), None)
        if call is None:
            raise ValueError("model replied without calling save_label")

        # the code knows these, so the model doesn't get to choose them
        label = BrandLabel.model_validate({**call.input, "id": bid, "snapshot_date": SNAPSHOT_DATE})
        missing = missing_items(label.model_dump(), page_text)
        if not missing or attempt == MAX_ATTEMPTS:
            return label, missing, attempt, tokens_in, tokens_out

        messages += [
            {"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in msg.content]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call.id, "content": FIX_PROMPT.format(missing=missing)},
            ]},
        ]


load_dotenv()
client = anthropic.Anthropic()
OUT.mkdir(parents=True, exist_ok=True)

brands = yaml.safe_load(open("evals/brands.yaml"))
only = set(sys.argv[1:])

for b in brands:
    bid = b["id"]
    out_path = OUT / f"{bid}.yaml"
    if bid == "starbucks" or (only and bid not in only) or out_path.exists():
        continue
    try:
        label, missing, attempts, t_in, t_out = draft(client, bid, SNAPSHOT_DIR / bid)
    except Exception as e:
        print(f"{bid}: failed: {type(e).__name__}: {str(e)[:200]}")
        continue

    out_path.write_text(yaml.safe_dump(label.model_dump(), sort_keys=False, allow_unicode=True))
    note = "all grounded" if not missing else f"{len(missing)} still not in text"
    print(f"{bid}: drafted in {attempts} attempt(s), {note}  (in {t_in}, out {t_out} tokens)")