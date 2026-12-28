from typing import Literal

import anthropic
from pydantic import BaseModel

IMAGE_JUDGE_MODEL = "claude-sonnet-5-5"


class SceneChoice(BaseModel):
    scene: int
    better: Literal["A", "B", "tie"]


class Choices(BaseModel):
    choices: list[SceneChoice]


PROMPT = """For each scene of a TV ad, two candidate images are described. Pick the image that fits the scene better
(shows what the scene talks about, suits the moment). Answer "tie" only if they are equally good.

{scenes}

Call the save_choices tool with one entry per scene."""

TOOL = {"name": "save_choices", "description": "Save the choices.", "input_schema": Choices.model_json_schema()}


def judge_images(client: anthropic.Anthropic, items: list[dict]):
    """items: dicts with scene (int), text, a (description), b (description)."""
    scenes = "\n\n".join(f"Scene {it['scene']}: {it['text']}\n  A: {it['a']}\n  B: {it['b']}" for it in items)
    msg = client.messages.create(model=IMAGE_JUDGE_MODEL, max_tokens=2000, tools=[TOOL],
                                 messages=[{"role": "user", "content": PROMPT.format(scenes=scenes)}])
    if msg.stop_reason == "max_tokens":
        raise ValueError("output hit max_tokens (truncated)")
    call = next((b for b in msg.content if b.type == "tool_use"), None)
    if call is None:
        raise ValueError("judge replied without calling save_choices")
    return Choices.model_validate(call.input)