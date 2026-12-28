import json
import random
import sys
from pathlib import Path

import yaml

from brandads.extract import MODEL

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("evals/human_judgments.yaml")
labels = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(Path("evals/labels").glob("*.yaml"))}
ref = yaml.safe_load(OUT.read_text()) if OUT.exists() else {}

items = [f"{v}/{bid}" for v in ("text", "full") for bid in labels]
random.Random(0).shuffle(items)

# --- phase 1: collect missing judgments by hand (skipped if the file is complete) ---
for key in items:
    if key in ref:
        continue
    variant, bid = key.split("/")
    pred = json.loads((Path("results/extraction") / MODEL / variant / f"{bid}.json").read_text())["profile"]
    print(f"\n[{len(ref) + 1}/{len(items)}] {bid}")
    print(f"  reference : {labels[bid]['homepage_feature']}")
    print(f"  prediction: {pred['homepage_feature']}")
    answer = ""
    while answer not in ("y", "n"):
        answer = input("  same main promotion? [y/n] ").strip().lower()
    ref[key] = answer == "y"
    OUT.write_text(yaml.safe_dump(ref, sort_keys=True))

# --- phase 2: compare with the main judge ---
pairs = []
for key in items:
    variant, bid = key.split("/")
    j = json.loads((Path("results/judge") / MODEL / variant / f"{bid}.json").read_text())
    pairs.append((key, ref[key], j["homepage_feature_match"], j["reason"]))

n = len(pairs)
agree = sum(r == j for _, r, j, _ in pairs) / n
p_r = sum(r for _, r, _, _ in pairs) / n
p_j = sum(j for _, _, j, _ in pairs) / n
p_chance = p_r * p_j + (1 - p_r) * (1 - p_j)
kappa = (agree - p_chance) / (1 - p_chance) if p_chance < 1 else 1.0

print(f"\nreference: {OUT.name}   items: {n}   agreement: {agree:.0%}   Cohen's kappa: {kappa:.2f}")
print(f"both yes: {sum(r and j for _, r, j, _ in pairs)}   both no: {sum(not r and not j for _, r, j, _ in pairs)}   "
      f"ref yes/judge no: {sum(r and not j for _, r, j, _ in pairs)}   ref no/judge yes: {sum(j and not r for _, r, j, _ in pairs)}")
for key, r, j, reason in pairs:
    if r != j:
        print(f"  DISAGREE {key:<18} ref={'y' if r else 'n'} judge={'y' if j else 'n'}  {reason[:90]}")