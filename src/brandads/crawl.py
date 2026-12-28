import json
import re
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from playwright.sync_api import Browser, Page

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 brandads-bot"
)
SETTLE_MS = 3000  # extra wait for JS-rendered content

CONSENT_BUTTONS = ["Agree", "Accept", "Accept All", "Accept all", "Accept Cookies", "I Accept", "OK", "Got it"]

POSITIVE = {
    "menu": 3, "shop": 3, "products": 3, "product": 2, "collections": 2, "collection": 2,
    "new": 2, "featured": 2, "deals": 2, "offers": 2, "rewards": 2, "about": 2, "story": 2,
    "men": 1, "women": 1, "kids": 1, "food": 1, "drinks": 1, "gifts": 1,
}
NEGATIVE = {
    "careers", "jobs", "privacy", "terms", "legal", "investor", "investors", "cookie", "cookies",
    "accessibility", "login", "signin", "sign", "account", "cart", "help", "support", "contact",
    "press", "sitemap", "locations", "locator", "faq", "policy",
}
SKIP_FILES = re.compile(r"\.(pdf|jpe?g|png|gif|zip)$", re.IGNORECASE)

BLOCK_PHRASES = ["access denied", "verify you are human", "are you a robot", "maintenance is in progress", "unusual traffic"]

LINKS_JS = "els => els.map(e => ({href: e.href, text: (e.innerText || '').trim()}))"

TEXT_JS = """
() => {
  const isBlock = el => !getComputedStyle(el).display.startsWith('inline');
  const isVisible = el => el.getClientRects().length > 0 && getComputedStyle(el).visibility !== 'hidden';
  const blocks = new Set();
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (!node.textContent.trim()) continue;
    let el = node.parentElement;
    while (el && el !== document.body && !isBlock(el)) el = el.parentElement;
    if (!el || el === document.body) continue;
    if (el.closest('footer, nav, header, svg, script, style, noscript')) continue;
    if (!isVisible(el)) continue;
    blocks.add(el);
  }
  return [...blocks]
    .map(el => ({tag: el.tagName.toLowerCase(), text: (el.innerText || '').trim().replace(/\\s+/g, ' ')}))
    .filter(b => b.text.length >= 3);
}
"""

IMAGES_JS = """
() => [...document.images].map(img => {
  const r = img.getBoundingClientRect();
  return {
    src: img.currentSrc || img.src,
    alt: img.alt || '',
    width: img.naturalWidth,
    height: img.naturalHeight,
    top: Math.round(r.top + window.scrollY),
  };
})
"""

MIN_IMAGE_SIDE = 200
IMAGE_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/gif": ".gif", "image/avif": ".avif"}


# ---------- link selection ----------

def normalize(url: str) -> str:
    p = urlparse(url)
    path = p.path.rstrip("/") or "/"
    return urlunparse((p.scheme, p.netloc.lower(), path, "", "", ""))


def host(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def score_link(url: str, text: str) -> float:
    tokens = set(re.findall(r"[a-z]+", f"{urlparse(url).path} {text}".lower()))
    if tokens & NEGATIVE:
        return -1
    return sum(POSITIVE.get(t, 0) for t in tokens)


def select_links(links: list[dict], base_url: str, k: int = 4) -> list[dict]:
    home = normalize(base_url)
    seen, candidates = set(), []
    for i, link in enumerate(links):
        href, text = link["href"], link.get("text", "")
        if not href.startswith("http") or host(href) != host(base_url) or SKIP_FILES.search(href):
            continue
        url = normalize(href)
        if url == home or url in seen:
            continue
        seen.add(url)
        score = score_link(url, text)
        if score > 0:
            candidates.append((score, i, url, text))
    candidates.sort(key=lambda c: (-c[0], c[1]))
    return [{"url": url, "text": text, "score": score} for score, _, url, text in candidates[:k]]


# ---------- page handling ----------

def dismiss_cookie_banner(page: Page) -> bool:
    for label in CONSENT_BUTTONS:
        button = page.get_by_role("button", name=label, exact=True)
        if button.count() and button.first.is_visible():
            try:
                button.first.click(timeout=2000)
                page.wait_for_timeout(500)
                return True
            except Exception:
                pass
    return False


def scroll_to_bottom(page: Page) -> None:
    # trigger lazy-loaded images
    for _ in range(10):
        page.mouse.wheel(0, 2000)
        page.wait_for_timeout(300)
    page.evaluate("window.scrollTo(0, 0)")


def extract_text(page: Page) -> list[dict]:
    seen, blocks = set(), []
    for b in page.evaluate(TEXT_JS):
        if b["text"] not in seen and not b["text"].lower().startswith("skip to"):
            seen.add(b["text"])
            blocks.append(b)
    return blocks


def filter_images(images: list[dict]) -> list[dict]:
    seen, keep = set(), []
    for img in images:
        src = img["src"]
        if not src.startswith("http") or src in seen:
            continue
        if min(img["width"], img["height"]) < MIN_IMAGE_SIDE:
            continue
        seen.add(src)
        keep.append(img)
    return keep


def save_images(page: Page, out_dir: Path) -> list[dict]:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for img in filter_images(page.evaluate(IMAGES_JS)):
        try:
            resp = page.request.get(img["src"], timeout=15_000)
        except Exception:
            continue
        ctype = resp.headers.get("content-type", "").split(";")[0]
        if not resp.ok or ctype not in IMAGE_EXT:
            continue
        name = f"{len(saved) + 1:03d}{IMAGE_EXT[ctype]}"
        (img_dir / name).write_bytes(resp.body())
        saved.append({**img, "file": name})
    (out_dir / "images.json").write_text(json.dumps(saved, indent=2))
    return saved


def looks_blocked(text_blocks: list[dict], n_images: int) -> bool:
    joined = " ".join(b["text"] for b in text_blocks).lower()
    if any(p in joined for p in BLOCK_PHRASES):
        return True
    return n_images == 0 and len(text_blocks) < 10


def snapshot_page(page: Page, url: str, out_dir: Path) -> dict:
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_timeout(SETTLE_MS)
    dismissed = dismiss_cookie_banner(page)
    scroll_to_bottom(page)

    out_dir.mkdir(parents=True, exist_ok=True)
    text = extract_text(page)
    images = save_images(page, out_dir)
    (out_dir / "page.html").write_text(page.content(), encoding="utf-8")
    (out_dir / "text.json").write_text(json.dumps(text, indent=2, ensure_ascii=False))
    page.screenshot(path=out_dir / "screenshot.png", full_page=True)

    meta = {
        "url": url, "final_url": page.url, "title": page.title(),
        "cookie_banner_dismissed": dismissed,
        "n_text_blocks": len(text), "n_images": len(images),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def crawl_brand(browser: Browser, brand: dict, out_dir: Path, max_pages: int = 4) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"id": brand["id"], "pages": 0, "text_blocks": 0, "images": 0, "errors": []}

    def record(meta: dict) -> None:
        summary["pages"] += 1
        summary["text_blocks"] += meta["n_text_blocks"]
        summary["images"] += meta["n_images"]

    context = browser.new_context(user_agent=USER_AGENT, viewport={"width": 1440, "height": 900})
    page = context.new_page()
    try:
        home = snapshot_page(page, brand["url"], out_dir / "home")
        record(home)
        if looks_blocked(json.loads((out_dir / "home" / "text.json").read_text()), home["n_images"]):
            summary["errors"].append("home: looks blocked (error/challenge page)")
            return summary

        links = page.eval_on_selector_all("a[href]", LINKS_JS)
        chosen = select_links(links, home["final_url"], k=max_pages)
        (out_dir / "links.json").write_text(json.dumps(chosen, indent=2))

        for i, link in enumerate(chosen, 1):
            try:
                record(snapshot_page(page, link["url"], out_dir / f"page_{i}"))
            except Exception as e:
                summary["errors"].append(f"{link['url']}: {type(e).__name__}: {str(e)[:120]}")
    except Exception as e:
        summary["errors"].append(f"home: {type(e).__name__}: {str(e)[:120]}")
    finally:
        context.close()
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    return summary