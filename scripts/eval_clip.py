import json
from collections import Counter
from pathlib import Path

import yaml

from brandads.clip_sort import CATEGORIES, USABLE

labels = yaml.safe_load(Path("evals/image_labels.yaml").read_text())
clip = {img["id"]: img for p in Path("data/images").glob("*.json") for img in json.loads(p.read_text())}

pairs = [(labels[i], clip[i]["clip_label"], clip[i]["to_vlm"]) for i in labels]
n = len(pairs)
print(f"labeled images: {n}")
print(f"category accuracy: {sum(h == c for h, c, _ in pairs) / n:.0%}\n")

cats = list(CATEGORIES)
conf = Counter((h, c) for h, c, _ in pairs)
print("rows = you, columns = CLIP")
print(f"{'':<14}" + "".join(f"{c[:10]:>11}" for c in cats))
for h in cats:
    print(f"{h:<14}" + "".join(f"{conf[(h, c)]:>11}" for c in cats))

tp = sum(h in USABLE and c in USABLE for h, c, _ in pairs)
fp = sum(h not in USABLE and c in USABLE for h, c, _ in pairs)
fn = sum(h in USABLE and c not in USABLE for h, c, _ in pairs)
print(f"\nusable?  precision {tp / (tp + fp):.0%}   recall {tp / (tp + fn):.0%}   (you marked {tp + fn} of {n} usable)")

usable = [v for h, _, v in pairs if h in USABLE]
sent = [h for h, _, v in pairs if v]
print(f"funnel: {sum(usable)}/{len(usable)} of your usable images were sent to the VLM; "
      f"{sum(h not in USABLE for h in sent)}/{len(sent)} of sent images are not usable")