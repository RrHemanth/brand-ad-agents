import sys
import urllib.request
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urljoin

import yaml

USER_AGENT = "brandads-bot"
TIMEOUT = 10


def check(b):
    robots_url = urljoin(b["url"], "/robots.txt")
    req = urllib.request.Request(robots_url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            lines = resp.read().decode("utf-8", errors="ignore").splitlines()
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(lines)
        status = "allowed" if rp.can_fetch(USER_AGENT, b["url"]) else "BLOCKED"
    except Exception as e:
        status = f"error: {type(e).__name__}: {e}"
    return f"{b['id']:<14} {status}"


path = sys.argv[1] if len(sys.argv) > 1 else "evals/brands.yaml"
brands = yaml.safe_load(open(path))

with ThreadPoolExecutor(max_workers=8) as pool:
    for line in pool.map(check, brands):
        print(line)