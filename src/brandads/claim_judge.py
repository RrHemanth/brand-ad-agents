from typing import Literal

import anthropic
from pydantic import BaseModel, Field

CLAIM_JUDGE_MODEL = "claude-sonnet-5-5"


class CheckedClaim(BaseModel):
    claim: str = Field(description="One factual claim a viewer would take from the ad.")
    verdict: Literal["supported", "unsupported"]
    evidence: str = Field(description="If supported: a short exact quote from the website text. Otherwise empty.")


class ClaimCheck(BaseModel):
    claims: list[CheckedClaim]


PROMPT = """Below is a 15-second TV ad for {name} and the text of the brand's website.

List every factual claim a viewer would take from the ad: product names, prices, offers, dates, availability,
product features. Skip pure mood or opinion lines (e.g. "savor the season").
For each claim, decide if the website text supports it. If supported, quote the supporting words exactly.

AD
{ad}

WEBSITE TEXT
{site}

Call the save_claims tool."""

TOOL = {"name": "save_claims", "description": "Save the checked claims.", "input_schema": ClaimCheck.model_json_schema()}


def ad_text(script: dict) -> str:
    lines = [f"[scene {n}] on screen: {s['on_screen_text']} | voiceover: {s['voiceover']}"
             for n, s in enumerate(script["scenes"], 1)]
    return "\n".join(lines + [f"[end] {script['cta']}"])


def check_claims(client: anthropic.Anthropic, name: str, script: dict, site_text: str):
    msg = client.messages.create(
        model=CLAIM_JUDGE_MODEL, max_tokens=4000, tools=[TOOL],
        messages=[{"role": "user", "content": PROMPT.format(name=name, ad=ad_text(script), site=site_text)}],
    )
    if msg.stop_reason == "max_tokens":
        raise ValueError("output hit max_tokens (truncated)")
    call = next((b for b in msg.content if b.type == "tool_use"), None)
    if call is None:
        raise ValueError("judge replied without calling save_claims")
    usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    return ClaimCheck.model_validate(call.input), usage