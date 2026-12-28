import json
import re
from pathlib import Path

QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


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