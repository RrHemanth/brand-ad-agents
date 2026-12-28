import anthropic
from pydantic import BaseModel, Field

JUDGE_MODEL = "claude-sonnet-5-5"


class Judgment(BaseModel):
    homepage_feature_match: bool = Field(
        description="True if the prediction describes the same main homepage promotion as the reference. Wording may differ.")
    summary_consistent: bool = Field(
        description="True if the predicted summary describes the same business as the reference and contradicts nothing in it.")
    tone_match: bool = Field(
        description="True if the predicted tone words broadly agree with the reference (shared or synonymous words, none contradictory).")
    reason: str = Field(description="One short sentence explaining the judgments.")


PROMPT = """You are grading a brand-profile extraction for {name} against a human-verified reference.
Judge meaning, not wording. Be strict on substance: a different promotion, product line or business is a mismatch.

Reference:
homepage_feature: {ref_feature}
summary: {ref_summary}
tone: {ref_tone}

Prediction:
homepage_feature: {pred_feature}
summary: {pred_summary}
tone: {pred_tone}

Call the save_judgment tool."""

TOOL = {
    "name": "save_judgment",
    "description": "Save the grading result.",
    "input_schema": Judgment.model_json_schema(),
}


def judge(client: anthropic.Anthropic, name: str, label: dict, pred: dict):
    prompt = PROMPT.format(
        name=name,
        ref_feature=label["homepage_feature"], ref_summary=label["summary"], ref_tone=", ".join(label["tone"]),
        pred_feature=pred["homepage_feature"], pred_summary=pred["summary"], pred_tone=", ".join(pred["tone"]),
    )
    msg = client.messages.create(
        model=JUDGE_MODEL, max_tokens=1000, tools=[TOOL],
        messages=[{"role": "user", "content": prompt}],
    )
    if msg.stop_reason == "max_tokens":
        raise ValueError("output hit max_tokens (truncated)")
    call = next((block for block in msg.content if block.type == "tool_use"), None)
    if call is None:
        raise ValueError("judge replied without calling save_judgment")
    usage = {"input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    return Judgment.model_validate(call.input), usage