from pathlib import Path

from PIL import Image

MIN_SIDE = 300
MAX_ASPECT = 3.0
DUP_BITS = 5  # dHash distance at or below this = same picture


def dhash(path: Path, size: int = 8) -> int:
    with Image.open(path) as im:
        small = im.convert("RGBA").convert("L").resize((size + 1, size), Image.LANCZOS)
    px = small.tobytes()  # one byte per pixel in "L" mode
    bits = 0
    for row in range(size):
        for col in range(size):
            left, right = px[row * (size + 1) + col], px[row * (size + 1) + col + 1]
            bits = (bits << 1) | (left > right)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def filter_images(images: list[dict]) -> tuple[list[dict], dict]:
    """images: dicts with 'id' and 'path'. Returns kept images (with size + hash) and funnel counts."""
    counts = {"total": len(images), "readable": 0, "big_enough": 0, "shape_ok": 0, "unique": 0}
    survivors = []
    for img in images:
        try:
            with Image.open(img["path"]) as im:
                w, h = im.size
            h_bits = dhash(Path(img["path"]))
        except Exception:
            continue
        counts["readable"] += 1
        if min(w, h) < MIN_SIDE:
            continue
        counts["big_enough"] += 1
        if max(w, h) / min(w, h) > MAX_ASPECT:
            continue
        counts["shape_ok"] += 1
        survivors.append({**img, "w": w, "h": h, "hash": h_bits})

    kept: list[dict] = []
    for img in sorted(survivors, key=lambda x: x["w"] * x["h"], reverse=True):  # largest first
        if all(hamming(img["hash"], k["hash"]) > DUP_BITS for k in kept):
            kept.append(img)
    counts["unique"] = len(kept)
    return kept, counts