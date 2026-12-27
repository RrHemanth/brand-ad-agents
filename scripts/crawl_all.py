import json
import sys
from datetime import date
from pathlib import Path

import yaml
from playwright.sync_api import sync_playwright

from brandads.crawl import crawl_brand

brands = yaml.safe_load(open("evals/brands.yaml"))
root = Path("data/snapshots") / date.today().isoformat()
force = "--force" in sys.argv

summaries = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    for b in brands:
        out_dir = root / b["id"]
        cached = out_dir / "summary.json"
        if cached.exists() and not force:
            print(f"{b['id']}: already crawled, skipping")
            summaries.append(json.loads(cached.read_text()))
            continue
        print(f"crawling {b['id']} ...", flush=True)
        summaries.append(crawl_brand(browser, b, out_dir))
    browser.close()

print(f"\n{'brand':<14}{'pages':>6}{'text':>6}{'imgs':>6}  errors")
for s in summaries:
    print(f"{s['id']:<14}{s['pages']:>6}{s['text_blocks']:>6}{s['images']:>6}  {len(s['errors'])}")
    for e in s["errors"]:
        print(f"{'':<14}  - {e}")