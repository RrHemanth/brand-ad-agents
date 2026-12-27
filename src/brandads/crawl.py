import json
import re
from pathlib import Path
from urllib.parse import urlparse, urlunparse

from playwright.sync_api import Page

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36 brandads-bot"
)
SETTLE_MS = 3000  # extra wait for JS-rendered content

CONSENT_BUTTONS = ["Agree", "Accept", "Accept All", "Accept all", "Accept Cookies", "I Accept", "OK", "Got it"]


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


def snapshot_page(page: Page, url: str, out_dir: Path) -> dict:
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_timeout(SETTLE_MS)
    dismissed = dismiss_cookie_banner(page)
    scroll_to_bottom(page)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "page.html").write_text(page.content(), encoding="utf-8")
    page.screenshot(path=out_dir / "screenshot.png", full_page=True)

    meta = {"url": url, "final_url": page.url, "title": page.title(), "cookie_banner_dismissed": dismissed}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta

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
SKIP_FILES = re.compile(r"\.(pdf|jpe?g|png|gif|zip)$", re.I)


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