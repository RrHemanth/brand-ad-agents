import re

from brandads.grounding import norm

SYMBOLS = re.compile(r"[®™©]")
COLOR_TOLERANCE = 40  # max RGB distance to count as the same color


def name_norm(s: str) -> str:
    return norm(SYMBOLS.sub("", s))


def names_match(a: str, b: str) -> bool:
    a, b = name_norm(a), name_norm(b)
    return bool(a) and bool(b) and (a in b or b in a)


def hex_to_rgb(h: str) -> tuple[int, int, int] | None:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        return None
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def colors_match(a: str, b: str) -> bool:
    ra, rb = hex_to_rgb(a), hex_to_rgb(b)
    if ra is None or rb is None:
        return False
    return sum((x - y) ** 2 for x, y in zip(ra, rb)) ** 0.5 <= COLOR_TOLERANCE


def recall(expected: list[str], predicted: list[str], match) -> float | None:
    if not expected:
        return None
    return sum(any(match(e, p) for p in predicted) for e in expected) / len(expected)


def grounding_rate(predicted: list[str], page_text: str) -> float | None:
    if not predicted:
        return None
    text = SYMBOLS.sub("", page_text)
    return sum(name_norm(p) in text for p in predicted) / len(predicted)


def slogan_correct(expected: str | None, predicted: str | None) -> bool:
    if not expected:
        return not predicted
    return bool(predicted) and names_match(expected, predicted)


def score(label: dict, pred: dict, page_text: str) -> dict:
    return {
        "product_recall": recall(label["products"], pred["products"], names_match),
        "product_grounding": grounding_rate(pred["products"], page_text),
        "color_recall": recall(label["colors"], pred["colors"], colors_match),
        "slogan_correct": float(slogan_correct(label.get("slogan"), pred.get("slogan"))),
    }