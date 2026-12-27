import sys
from datetime import date
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

from brandads.crawl import crawl_brand

brand_id = sys.argv[1]
path = sys.argv[2] if len(sys.argv) > 2 else "evals/brands.yaml"
brand = {b["id"]: b for b in yaml.safe_load(open(path))}[brand_id]
out_dir = Path("data/snapshots") / date.today().isoformat() / brand_id

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    print(crawl_brand(browser, brand, out_dir))
    browser.close()