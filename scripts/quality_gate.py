import json
import sys
from pathlib import Path

from brandads.script import MAX_SCREEN_WORDS, MAX_WORDS, SCRIPT_MODEL

THRESHOLDS = {
    "graph": {"max_unsupported": 0.05, "min_faithful": 0.85, "min_coverage": 0.75},
    "grounded": {"max_unsupported": 0.05, "min_faithful": 0.80, "min_coverage": 0.60},
}
SCRIPTS = Path("results/scripts") / SCRIPT_MODEL
JUDGED = Path("results/script_judge") / SCRIPT_MODEL
COVERAGE = Path("results/coverage_judge") / SCRIPT_MODEL

failures = []


def load(folder: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


for system, t in THRESHOLDS.items():
    judged = load(JUDGED / system)
    covered = load(COVERAGE / system)
    if not judged:
        failures.append(f"{system}: no judged results found")
        continue
    claims = [c for j in judged for c in j["claims"]]
    unsupported = sum(c["verdict"] == "unsupported" for c in claims) / max(len(claims), 1)
    faithful = sum(all(c["verdict"] == "supported" for c in j["claims"]) for j in judged) / len(judged)
    coverage = sum(sum(i["covered"] for i in c["items"]) / len(c["items"]) for c in covered) / max(len(covered), 1)
    print(f"{system:<9} unsupported {unsupported:.1%}  faithful {faithful:.0%}  coverage {coverage:.0%}")
    if unsupported > t["max_unsupported"]:
        failures.append(f"{system}: unsupported claims {unsupported:.1%} > {t['max_unsupported']:.0%}")
    if faithful < t["min_faithful"]:
        failures.append(f"{system}: faithful ads {faithful:.0%} < {t['min_faithful']:.0%}")
    if coverage < t["min_coverage"]:
        failures.append(f"{system}: brief coverage {coverage:.0%} < {t['min_coverage']:.0%}")

# structural checks on every graph script
for rec in load(SCRIPTS / "graph"):
    s, name = rec["script"], f"{rec['id']}__{rec['mode']}"
    if s is None:
        failures.append(f"{name}: no valid script")
        continue
    passages = {p for p, _ in rec["passages"]}
    words = sum(len(sc["voiceover"].split()) for sc in s["scenes"])
    if not 3 <= len(s["scenes"]) <= 5:
        failures.append(f"{name}: {len(s['scenes'])} scenes")
    if words > MAX_WORDS:
        failures.append(f"{name}: {words} voiceover words > {MAX_WORDS}")
    for n, sc in enumerate(s["scenes"], 1):
        if len(sc["on_screen_text"].split()) > MAX_SCREEN_WORDS:
            failures.append(f"{name} scene {n}: on-screen text too long")
        for c in sc["claims"]:
            if c["source"] not in passages:
                failures.append(f"{name} scene {n}: claim cites unknown passage {c['source']}")

if failures:
    print(f"\nQUALITY GATE FAILED ({len(failures)} problems):")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("\nquality gate passed")