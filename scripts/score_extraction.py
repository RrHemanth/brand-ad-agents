import json
import random
from pathlib import Path

import yaml

from brandads.extract import MODEL, VARIANTS
from brandads.grounding import snapshot_text
from brandads.scoring import score
from brandads.snapshot import SNAPSHOT_DIR

METRICS = ["product_recall", "product_grounding", "color_recall", "slogan_correct"]
RESULTS = Path("results/extraction") / MODEL


def mean(xs):
    return sum(xs) / len(xs)


def bootstrap_ci(values, n=10_000, seed=0):
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


labels = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(Path("evals/labels").glob("*.yaml"))}
texts = {bid: snapshot_text(SNAPSHOT_DIR / bid) for bid in labels}

rows = []
for variant in VARIANTS:
    for bid, label in labels.items():
        rec = json.loads((RESULTS / variant / f"{bid}.json").read_text())
        rows.append({
            "variant": variant, "id": bid,
            **score(label, rec["profile"], texts[bid]),
            "tokens_in": rec["input_tokens"], "tokens_out": rec["output_tokens"],
            "seconds": rec["seconds"], "first_try": rec.get("attempts", 1) == 1,
        })

Path("results/extraction_scores.json").write_text(json.dumps(rows, indent=2))

print(f"model: {MODEL}, brands: {len(labels)}\n")
print(f"{'metric':<20}" + "".join(f"{v:<22}" for v in VARIANTS))
for m in METRICS:
    cells = []
    for v in VARIANTS:
        vals = [r[m] for r in rows if r["variant"] == v and r[m] is not None]
        lo, hi = bootstrap_ci(vals)
        cells.append(f"{mean(vals):.2f} [{lo:.2f}, {hi:.2f}]")
    print(f"{m:<20}" + "".join(f"{c:<22}" for c in cells))

print()
for name, key in [("avg tokens in", "tokens_in"), ("avg tokens out", "tokens_out"), ("avg seconds", "seconds")]:
    print(f"{name:<20}" + "".join(f"{mean([r[key] for r in rows if r['variant'] == v]):<22.1f}" for v in VARIANTS))
print(f"{'first-try valid':<20}" + "".join(
    f"{mean([r['first_try'] for r in rows if r['variant'] == v]):<22.0%}" for v in VARIANTS))