import json
from pathlib import Path

import yaml

from brandads.claim_judge import JUDGE_SUFFIX, ad_text
from brandads.scoring import name_norm
from brandads.script import SCRIPT_MODEL

labels = {p.stem: yaml.safe_load(p.read_text()) for p in Path("evals/labels").glob("*.yaml")}
scripts = Path("results/scripts") / SCRIPT_MODEL
judged = Path("results/script_judge") / (SCRIPT_MODEL + JUDGE_SUFFIX)
covered_dir = Path("results/coverage_judge") / SCRIPT_MODEL


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


print(f"{'system':<10}{'ads':>5}{'1st-try ok':>12}{'rule errs':>10}{'claims/ad':>11}{'unsupported':>13}"
      f"{'faithful ads':>14}{'cover exact':>13}{'cover judged':>14}{'bad quotes':>12}")
for system in ("graph", "grounded", "baseline"):
    recs = [json.loads(p.read_text()) for p in sorted((scripts / system).glob("*.json"))]
    judg = [json.loads(p.read_text()) for p in sorted((judged / system).glob("*.json"))]
    cov = [json.loads(p.read_text()) for p in sorted((covered_dir / system).glob("*.json"))]

    claims = [c for j in judg for c in j["claims"]]
    unsupported = sum(c["verdict"] == "unsupported" for c in claims)
    faithful = [all(c["verdict"] == "supported" for c in j["claims"]) for j in judg]
    supported = [c for c in claims if c["verdict"] == "supported"]
    bad_quotes = sum(not c["quote_found"] for c in supported)

    exact = []
    for r in recs:
        if r["mode"] == "brief" and r["script"]:
            text = name_norm(ad_text(r["script"]))
            items = labels[r["id"]]["brief_should_mention"]
            exact.append(sum(name_norm(i) in text for i in items) / len(items))
    judged_cov = [mean([i["covered"] for i in c["items"]]) for c in cov]

    print(f"{system:<10}{len(recs):>5}{mean([r['attempts'] == 1 for r in recs]):>12.0%}"
          f"{sum(bool(r['errors']) for r in recs):>10}{len(claims) / max(len(judg), 1):>11.1f}"
          f"{unsupported / max(len(claims), 1):>13.0%}{mean(faithful):>14.0%}{mean(exact):>13.0%}"
          f"{mean(judged_cov):>14.0%}{bad_quotes:>7}/{len(supported):<4}")