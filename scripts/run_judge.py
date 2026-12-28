import json
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.extract import MODEL, VARIANTS
from brandads.judge import JUDGE_MODEL, judge

load_dotenv()
client = anthropic.Anthropic()

brands = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}
labels = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(Path("evals/labels").glob("*.yaml"))}

for variant in VARIANTS:
    out_dir = Path("results/judge") / MODEL / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for bid, label in labels.items():
        out = out_dir / f"{bid}.json"
        if out.exists():
            continue
        pred = json.loads((Path("results/extraction") / MODEL / variant / f"{bid}.json").read_text())["profile"]
        try:
            j, usage = judge(client, brands[bid]["name"], label, pred)
        except Exception as e:
            print(f"{variant:<7} {bid:<12} failed: {type(e).__name__}: {str(e)[:150]}")
            continue
        out.write_text(json.dumps({"id": bid, "variant": variant, "judge": JUDGE_MODEL,
                                   **usage, **j.model_dump()}, indent=2, ensure_ascii=False))
        marks = "".join("Y" if v else "n" for v in
                        (j.homepage_feature_match, j.summary_consistent, j.tone_match))
        print(f"{variant:<7} {bid:<12} feature/summary/tone = {marks}   {j.reason[:70]}")