import json
import re
from pathlib import Path

QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
SYMBOLS = re.compile(r"[®™©]")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.translate(QUOTES)).strip().lower()


def snapshot_text(brand_dir: Path) -> str:
    files = sorted(brand_dir.glob("*/text.json"))
    return norm(" ".join(b["text"] for f in files for b in json.loads(f.read_text())))


def grounded_items(label: dict) -> list[str]:
    slogan = [label["slogan"]] if label.get("slogan") else []
    return slogan + label["products"] + label["brief_should_mention"]


def missing_items(label: dict, text: str) -> list[str]:
    return [i for i in grounded_items(label) if norm(i) not in text]


def in_text(phrase: str, page_text: str) -> bool:
    return norm(SYMBOLS.sub("", phrase)) in SYMBOLS.sub("", page_text)


def ground_slogan(profile: dict, page_text: str) -> tuple[dict, bool]:
    slogan = profile.get("slogan")
    if slogan and not in_text(slogan, page_text):
        return {**profile, "slogan": None}, True
    return profile, False