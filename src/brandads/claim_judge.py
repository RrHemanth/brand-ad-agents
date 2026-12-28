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


class ItemCoverage(BaseModel):
    item: str
    covered: bool = Field(description="True if the ad clearly conveys this item (same product or offer). Wording may differ.")


class Coverage(BaseModel):
    items: list[ItemCoverage]


CLAIMS_PROMPT = """Below is a 15-second TV ad for {name} and the text of the brand's website.

List every factual claim a viewer would take from the ad: product names, prices, offers, dates, availability,
product features. Skip pure mood or opinion lines (e.g. "savor the season").
For each claim, decide if the website text supports it. If supported, quote the supporting words exactly.

AD
{ad}

WEBSITE TEXT
{site}

Call the save_claims tool."""

COVERAGE_PROMPT = """Below is a 15-second TV ad and a list of items the ad was supposed to mention.
For each item, decide if the ad clearly conveys it: the same product or offer, in any wording.
A related but different product or offer does not count.

AD
{ad}

ITEMS
{items}

Call the save_coverage tool with one entry per item, in the same order."""

CLAIMS_TOOL = {"name": "save_claims", "description": "Save the checked claims.",
               "input_schema": ClaimCheck.model_json_schema()}
COVERAGE_TOOL = {"name": "save_coverage", "description": "Save item coverage.",
                 "input_schema": Coverage.model_json_schema()}


def ad_text(script: dict) -> str:
    lines = [f"[scene {n}] on screen: {s['on_screen_text']} | voiceover: {s['voiceover']}"
             for n, s in enumerate(script["scenes"], 1)]
    return "\n".join(lines + [f"[end] {script['cta']}"])


def _call(client: anthropic.Anthropic, prompt: str, tool: dict):
    msg = client.messages.create(model=CLAIM_JUDGE_MODEL, max_tokens=4000, tools=[tool],
                                 messages=[{"role": "user", "content": prompt}])
    if msg.stop_reason == "max_tokens":
        raise ValueError("output hit max_tokens (truncated)")
    call = next((b for b in msg.content if b.type == "tool_use"), None)
    if call is None:
        raise ValueError(f"judge replied without calling {tool['name']}")
    return call.input, {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}


def check_claims(client: anthropic.Anthropic, name: str, script: dict, site_text: str):
    data, usage = _call(client, CLAIMS_PROMPT.format(name=name, ad=ad_text(script), site=site_text), CLAIMS_TOOL)
    return ClaimCheck.model_validate(data), usage


def check_coverage(client: anthropic.Anthropic, script: dict, items: list[str]):
    prompt = COVERAGE_PROMPT.format(ad=ad_text(script), items="\n".join(f"- {i}" for i in items))
    data, usage = _call(client, prompt, COVERAGE_TOOL)
    return Coverage.model_validate(data), usage