import sys
from datetime import date
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

from brandads.crawl import USER_AGENT, snapshot_page

brand_id = sys.argv[1]
brands = {b["id"]: b for b in yaml.safe_load(open("evals/brands.yaml"))}
brand = brands[brand_id]

out_dir = Path("data/snapshots") / date.today().isoformat() / brand_id / "home"

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(user_agent=USER_AGENT, viewport={"width": 1440, "height": 900})
    meta = snapshot_page(page, brand["url"], out_dir)
    browser.close()

print(meta)
print(f"saved to {out_dir}")