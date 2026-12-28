import json
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from brandads.extract import MODEL

SECOND_MODEL = "claude-opus-5-5"
OUT = Path("evals/second_judgments.yaml")


class Verdict(BaseModel):
    same_promotion: bool = Field(
        description="True if an ad built around the prediction would be about the same main promotion as the reference.")


PROMPT = """Reference homepage promotion: {ref}
Predicted homepage promotion: {pred}

Would an ad built around the prediction be about the same main promotion as the reference?
Different wording or extra detail is fine. A different promotion, or one too vague to tell, is not.
Call the save_verdict tool."""

TOOL = {"name": "save_verdict", "description": "Save the verdict.", "input_schema": Verdict.model_json_schema()}

load_dotenv()
client = anthropic.Anthropic()
labels = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(Path("evals/labels").glob("*.yaml"))}
verdicts = yaml.safe_load(OUT.read_text()) if OUT.exists() else {}

for variant in ("text", "full"):
    for bid, label in labels.items():
        key = f"{variant}/{bid}"
        if key in verdicts:
            continue
        pred = json.loads((Path("results/extraction") / MODEL / variant / f"{bid}.json").read_text())["profile"]
        msg = client.messages.create(
            model=SECOND_MODEL, max_tokens=500, tools=[TOOL],
            messages=[{"role": "user", "content": PROMPT.format(ref=label["homepage_feature"], pred=pred["homepage_feature"])}],
        )
        call = next((b for b in msg.content if b.type == "tool_use"), None)
        if call is None:
            print(f"{key}: no verdict")
            continue
        verdicts[key] = Verdict.model_validate(call.input).same_promotion
        OUT.write_text(yaml.safe_dump(verdicts, sort_keys=True))
        print(f"{key:<18} {'y' if verdicts[key] else 'n'}")