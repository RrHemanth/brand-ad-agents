import base64
import io
import json
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # full-page screenshots can be very tall

SNAPSHOT_DATE = "2026-12-28"
SNAPSHOT_DIR = Path("data/snapshots") / SNAPSHOT_DATE


def page_dirs(brand_dir: Path) -> list[Path]:
    return [brand_dir / "home"] + sorted(brand_dir.glob("page_*"))


def load_text(brand_dir: Path, max_chars: int = 15_000) -> str:
    dirs = [d for d in page_dirs(brand_dir) if (d / "text.json").exists()]
    per_page = max_chars // max(len(dirs), 1)
    parts = []
    for d in dirs:
        meta = json.loads((d / "meta.json").read_text())
        lines = [b["text"] for b in json.loads((d / "text.json").read_text())]
        body = "\n".join(lines)[:per_page]
        parts.append(f"## {d.name}: {meta['title']} ({meta['final_url']})\n{body}")
    return "\n\n".join(parts)


def screenshot_b64(path: Path, crop_height: int = 2700, max_side: int = 1568) -> str:
    im = Image.open(path).convert("RGB")
    im = im.crop((0, 0, im.width, min(im.height, crop_height)))
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def palette(path: Path, n: int = 8, min_dist: float = 20) -> list[tuple[str, float]]:
    im = Image.open(path).convert("RGB")
    im = im.resize((max(1, im.width // 4), max(1, im.height // 4)), Image.NEAREST)
    total = im.width * im.height
    counts = sorted(im.getcolors(total), reverse=True)
    picked = []
    for count, rgb in counts:
        if all(sum((a - b) ** 2 for a, b in zip(rgb, p)) ** 0.5 >= min_dist for p, _ in picked):
            picked.append((rgb, count))
        if len(picked) == n:
            break
    return [("#%02X%02X%02X" % rgb, round(c / total, 3)) for rgb, c in picked]