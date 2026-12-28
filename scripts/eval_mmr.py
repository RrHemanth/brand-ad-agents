import json
import random
from itertools import combinations
from pathlib import Path

import anthropic
from dotenv import load_dotenv

from brandads.graph import load_graph
from brandads.image_judge import judge_images
from brandads.retrieval import embedder
from brandads.script import SCRIPT_MODEL
from brandads.templates import mmr_select

load_dotenv()
client = anthropic.Anthropic()
rng = random.Random(0)
wins = {"writer": 0, "mmr": 0, "tie": 0}
diversity = {"writer": [], "mmr": []}
repeats = {"writer": 0, "mmr": 0}
same = skipped = 0


def avg_pairwise_sim(descs: list[str]) -> float | None:
    if len(descs) < 2:
        return None
    v = embedder().encode(descs, normalize_embeddings=True)
    sims = [float(v[i] @ v[j]) for i, j in combinations(range(len(v)), 2)]
    return sum(sims) / len(sims)


for path in sorted((Path("results/scripts") / SCRIPT_MODEL / "grounded").glob("*.json")):
    rec = json.loads(path.read_text())
    if not rec["script"]:
        continue
    g = load_graph(Path("data/graphs") / f"{rec['id']}.json")
    images = [(n, a["description"]) for n, a in g.nodes(data=True) if a["type"] == "image" and a.get("usable")][:25]
    desc = dict(images)
    scenes = rec["script"]["scenes"]
    texts = [f"{s['on_screen_text']}. {s['voiceover']}" for s in scenes]
    picks = {"writer": [s["image_id"] for s in scenes], "mmr": mmr_select(texts, images)}

    for m, ids in picks.items():
        used = [i for i in ids if i in desc]
        repeats[m] += len(used) != len(set(used))
        d = avg_pairwise_sim([desc[i] for i in used])
        if d is not None:
            diversity[m].append(d)

    items, flipped = [], {}
    for n, (w, m, t) in enumerate(zip(picks["writer"], picks["mmr"], texts), 1):
        if w not in desc or m not in desc:
            skipped += 1
            continue
        if w == m:
            same += 1
            continue
        flip = rng.random() < 0.5  # random A/B order, so position can't bias the judge
        a, b = (m, w) if flip else (w, m)
        flipped[n] = flip
        items.append({"scene": n, "text": t, "a": desc[a], "b": desc[b]})
    if not items:
        continue
    for c in judge_images(client, items).choices:
        if c.better == "tie" or c.scene not in flipped:
            wins["tie"] += c.better == "tie"
            continue
        a_is_mmr = flipped[c.scene]
        winner = "mmr" if (c.better == "A") == a_is_mmr else "writer"
        wins[winner] += 1
    print(f"{rec['id']:<12} {rec['mode']:<8} judged {len(items)} differing scenes")

def mean(xs):
    return sum(xs) / len(xs)


print(f"\nscenes with the same pick: {same}   skipped (a text-only scene on either side): {skipped}")
print(f"fit (blind judge): writer {wins['writer']}  mmr {wins['mmr']}  tie {wins['tie']}")
print(f"avg similarity between an ad's images (lower = more varied): "
      f"writer {mean(diversity['writer']):.3f}   mmr {mean(diversity['mmr']):.3f}")
print(f"ads repeating an image: writer {repeats['writer']}   mmr {repeats['mmr']}")