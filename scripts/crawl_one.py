import json
import sys
from datetime import date
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

from brandads.crawl import USER_AGENT, select_links, snapshot_page

LINKS_JS = "els => els.map(e => ({href: e.href, text: (e.innerText || '').trim()}))"

brand_id = sys.argv[1]
brands = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}
brand = brands[brand_id]

out_dir = Path("data/snapshots") / date.today().isoformat() / brand_id

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(user_agent=USER_AGENT, viewport={"width": 1440, "height": 900})

    home = snapshot_page(page, brand["url"], out_dir / "home")
    links = page.eval_on_selector_all("a[href]", LINKS_JS)
    chosen = select_links(links, home["final_url"])
    (out_dir / "links.json").write_text(json.dumps(chosen, indent=2))

    for i, link in enumerate(chosen, 1):
        try:
            snapshot_page(page, link["url"], out_dir / f"page_{i}")
        except Exception as e:
            print(f"failed {link['url']}: {type(e).__name__}: {e}")

    browser.close()

print(f"{len(links)} links found on homepage, chosen:")
for c in chosen:
    print(f"  {c['score']:>3}  {c['url']}  ({c['text'][:40]})")
print(f"saved to {out_dir}")