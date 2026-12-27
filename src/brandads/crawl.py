import json
from pathlib import Path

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