import json
import sys
import time
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.extract import MODEL, VARIANTS, extract
from brandads.snapshot import SNAPSHOT_DIR

variants = sys.argv[1:] or list(VARIANTS)

load_dotenv()
client = anthropic.Anthropic()
brands = yaml.safe_load(open("evals/brands.yaml"))

for variant in variants:
    out_dir = Path("results/extraction") / MODEL / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    for b in brands:
        out = out_dir / f"{b['id']}.json"
        if out.exists():
            continue
        start = time.perf_counter()
        try:
            profile, usage = extract(client, b, SNAPSHOT_DIR / b["id"], variant)
        except Exception as e:
            print(f"{variant:<7} {b['id']:<12} failed: {type(e).__name__}: {str(e)[:150]}")
            continue
        record = {
            "id": b["id"], "variant": variant, "model": MODEL,
            "seconds": round(time.perf_counter() - start, 2), **usage,
            "profile": profile.model_dump(),
        }
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(f"{variant:<7} {b['id']:<12} {record['seconds']:>5}s  in {usage['input_tokens']:>6}  out {usage['output_tokens']:>4}")