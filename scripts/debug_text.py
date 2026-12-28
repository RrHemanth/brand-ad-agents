import sys

from playwright.sync_api import sync_playwright

from brandads.crawl import SETTLE_MS, USER_AGENT, dismiss_cookie_banner, scroll_to_bottom

url, needle = sys.argv[1], sys.argv[2]

JS = """
needle => {
  const rules = ['footer', 'nav', 'header', 'svg', 'script', 'style', 'noscript', '[aria-hidden="true"]'];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const out = [];
  while (walker.nextNode()) {
    const node = walker.currentNode;
    if (!node.textContent.includes(needle)) continue;
    const el = node.parentElement;
    const excludedBy = {};
    for (const rule of rules) {
      const hit = el.closest(rule);
      if (hit) {
        const cls = typeof hit.className === 'string' ? hit.className.split(' ')[0] : '';
        excludedBy[rule] = hit.tagName.toLowerCase() + (cls ? '.' + cls : '');
      }
    }
    out.push({
      tag: el.tagName.toLowerCase(),
      text: node.textContent.trim().slice(0, 80),
      visible: el.getClientRects().length > 0,
      excluded_by: excludedBy,
    });
  }
  return out;
}
"""

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(user_agent=USER_AGENT, viewport={"width": 1440, "height": 900})
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_timeout(SETTLE_MS)
    dismiss_cookie_banner(page)
    scroll_to_bottom(page)
    for hit in page.evaluate(JS, needle):
        print(hit)
    browser.close()