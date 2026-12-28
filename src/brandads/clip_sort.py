import numpy as np
from PIL import Image

CLIP_MODEL = "clip-ViT-B-32"
CATEGORIES = {
    "product": "a studio photo of a single product",
    "food_drink": "an appetizing close-up photo of food or a drink",
    "lifestyle": "a photo of people in a real-world scene",
    "text_graphic": "a graphic or banner with a lot of text",
    "logo": "a logo or icon on a plain background",
    "other": "a screenshot, map, chart or diagram",
}
USABLE = ("product", "food_drink", "lifestyle")

_model = None


def clip():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(CLIP_MODEL)
    return _model


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def classify(paths: list[str]) -> list[dict]:
    names = list(CATEGORIES)
    text_vecs = clip().encode(list(CATEGORIES.values()), normalize_embeddings=True)
    images = [Image.open(p).convert("RGB") for p in paths]
    img_vecs = clip().encode(images, normalize_embeddings=True, batch_size=32)
    probs = softmax(100 * img_vecs @ text_vecs.T)  # CLIP's standard temperature
    results = []
    for row in probs:
        p = dict(zip(names, row.round(3).tolist()))
        results.append({"clip_label": names[int(row.argmax())], "clip_probs": p,
                        "usable_score": round(sum(p[c] for c in USABLE), 3)})
    return results