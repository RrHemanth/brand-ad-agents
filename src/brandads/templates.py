import json
from pathlib import Path

import numpy as np

from brandads.retrieval import embedder

TEMPLATES = json.loads((Path(__file__).parent / "templates.json").read_text())
MMR_LAMBDA = 0.7  # weight on relevance; the rest is the diversity penalty


def brand_style_text(brand: dict) -> str:
    # style only: the summary describes the business, which pulls every brand toward "deal"
    return ", ".join(t.lower() for t in brand["tone"])


def match_templates(brand: dict) -> list[tuple[str, float]]:
    vecs = embedder().encode([t["style"] for t in TEMPLATES], normalize_embeddings=True)
    q = embedder().encode([brand_style_text(brand)], normalize_embeddings=True)[0]
    scores = vecs @ q
    return sorted(((t["id"], round(float(s), 3)) for t, s in zip(TEMPLATES, scores)), key=lambda x: -x[1])


def mmr_select(scene_texts: list[str], images: list[tuple[str, str]], lam: float = MMR_LAMBDA) -> list[str | None]:
    """Pick one image per scene: relevance to the scene minus similarity to images already picked."""
    if not images:
        return [None] * len(scene_texts)
    img_vecs = embedder().encode([desc for _, desc in images], normalize_embeddings=True)
    scene_vecs = embedder().encode(scene_texts, normalize_embeddings=True)
    chosen: list[int] = []
    for s in scene_vecs:
        relevance = img_vecs @ s
        if chosen:
            redundancy = (img_vecs @ img_vecs[chosen].T).max(axis=1)
        else:
            redundancy = np.zeros(len(images))
        score = lam * relevance - (1 - lam) * redundancy
        score[chosen] = -np.inf  # never reuse an image while others remain
        if len(chosen) == len(images):
            score = lam * relevance  # ran out: allow reuse
        chosen.append(int(score.argmax()))
    return [images[i][0] for i in chosen]


def dedupe_picks(scene_texts: list[str], picks: list[str | None], images: list[tuple[str, str]]) -> list[str | None]:
    """Keep the writer's picks; replace a repeated image with the most relevant unused one."""
    used, out = set(), []
    unused = [(i, d) for i, d in images if i not in set(picks)]
    vecs = embedder().encode([d for _, d in unused], normalize_embeddings=True) if unused else None
    for text, pick in zip(scene_texts, picks):
        if pick is None or pick not in used:
            out.append(pick)
            used.add(pick)
            continue
        if not unused:
            out.append(pick)  # nothing else available: allow the repeat
            continue
        q = embedder().encode([text], normalize_embeddings=True)[0]
        best = int((vecs @ q).argmax())
        out.append(unused[best][0])
        used.add(unused[best][0])
        unused.pop(best)
        vecs = np.delete(vecs, best, axis=0)
    return out

def fill_text_scenes(scene_texts: list[str], picks: list[str | None], images: list[tuple[str, str]],
                     min_images: int = 8) -> list[str | None]:
    """Give text-only scenes the most relevant unused image, if the brand has enough images."""
    if len(images) < min_images or None not in picks:
        return picks
    unused = [(i, d) for i, d in images if i not in set(picks)]
    if not unused:
        return picks
    vecs = embedder().encode([d for _, d in unused], normalize_embeddings=True)
    out = []
    for text, pick in zip(scene_texts, picks):
        if pick is not None or not unused:
            out.append(pick)
            continue
        q = embedder().encode([text], normalize_embeddings=True)[0]
        best = int((vecs @ q).argmax())
        out.append(unused.pop(best)[0])
        vecs = np.delete(vecs, best, axis=0)
    return out