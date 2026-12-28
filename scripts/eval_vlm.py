import json
from collections import Counter
from pathlib import Path

import yaml

from brandads.clip_sort import CATEGORIES, USABLE
from brandads.vlm import VLM_MODEL

human = yaml.safe_load(Path("evals/image_labels.yaml").read_text())
clip = {img["id"]: img for p in Path("data/images").glob("*.json") for img in json.loads(p.read_text())}
vlm = {r["id"]: r for r in (json.loads(p.read_text()) for p in (Path("results/vlm") / VLM_MODEL).rglob("*.json"))}


def report(name: str, category: dict, usable: dict) -> None:
    ids = [i for i in human if i in category]
    acc = sum(human[i] == category[i] for i in ids) / len(ids)
    tp = sum(human[i] in USABLE and usable[i] for i in ids)
    fp = sum(human[i] not in USABLE and usable[i] for i in ids)
    fn = sum(human[i] in USABLE and not usable[i] for i in ids)
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    print(f"{name:<16} n={len(ids):<3} category acc {acc:>4.0%}   usable precision {prec:>4.0%}   recall {rec:>4.0%}")


report("clip", {i: c["clip_label"] for i, c in clip.items()}, {i: c["clip_label"] in USABLE for i, c in clip.items()})
report("vlm (category)", {i: v["category"] for i, v in vlm.items()}, {i: v["category"] in USABLE for i, v in vlm.items()})
report("vlm (flag)", {i: v["category"] for i, v in vlm.items()}, {i: v["usable_in_video"] for i, v in vlm.items()})

cats = list(CATEGORIES)
conf = Counter((human[i], vlm[i]["category"]) for i in human if i in vlm)
print("\nvision model: rows = you, columns = model")
print(f"{'':<14}" + "".join(f"{c[:10]:>11}" for c in cats))
for h in cats:
    print(f"{h:<14}" + "".join(f"{conf[(h, c)]:>11}" for c in cats))

tokens_in = sum(v["input_tokens"] for v in vlm.values())
tokens_out = sum(v["output_tokens"] for v in vlm.values())
print(f"\n{len(vlm)} images labeled, {tokens_in:,} input + {tokens_out:,} output tokens "
      f"(avg {tokens_in // len(vlm)} in per image)")