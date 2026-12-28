import random
from pathlib import Path

import yaml

from brandads.graph import load_graph
from brandads.retrieval import PassageIndex
from brandads.scoring import name_norm

METHODS = ["keyword", "dense", "hybrid", "graph_hybrid"]
KS = [3, 5, 10]


def mean(xs):
    return sum(xs) / len(xs)


def bootstrap_ci(values, n=10_000, seed=0):
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


labels = {p.stem: yaml.safe_load(p.read_text()) for p in sorted(Path("evals/labels").glob("*.yaml"))}
scores = {(m, k): [] for m in METHODS for k in KS}

for bid, label in labels.items():
    idx = PassageIndex.from_graph(load_graph(Path("data/graphs") / f"{bid}.json"))
    text_of = dict(zip(idx.ids, idx.texts))
    items = [name_norm(i) for i in label["brief_should_mention"]]
    for m in METHODS:
        for k in KS:
            top = " ".join(name_norm(text_of[p]) for p in getattr(idx, m)(label["brief"], k))
            scores[(m, k)].append(sum(i in top for i in items) / len(items))

print(f"retrieval recall@k over {len(labels)} briefs (query = brief text)\n")
print(f"{'method':<10}" + "".join(f"{'recall@' + str(k):<22}" for k in KS))
for m in METHODS:
    cells = []
    for k in KS:
        vals = scores[(m, k)]
        lo, hi = bootstrap_ci(vals)
        cells.append(f"{mean(vals):.2f} [{lo:.2f}, {hi:.2f}]")
    print(f"{m:<10}" + "".join(f"{c:<22}" for c in cells))