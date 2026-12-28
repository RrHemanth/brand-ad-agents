import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic
import yaml
from dotenv import load_dotenv

from brandads.extract import MODEL as EXTRACT_MODEL
from brandads.vlm import VLM_MODEL, label_image

load_dotenv()
client = anthropic.Anthropic()
human = yaml.safe_load(Path("evals/image_labels.yaml").read_text())
out_root = Path("results/vlm") / VLM_MODEL


def out_path(bid: str, image_id: str) -> Path:
    return out_root / bid / (image_id.split(":", 1)[1].replace("/", "__") + ".json")


jobs = []
for b in yaml.safe_load(open("evals/brands.yaml")):
    products = json.loads((Path("results/extraction") / EXTRACT_MODEL / "full" / f"{b['id']}.json").read_text())["profile"]["products"]
    for img in json.loads((Path("data/images") / f"{b['id']}.json").read_text()):
        if (img["to_vlm"] or img["id"] in human) and not out_path(b["id"], img["id"]).exists():
            jobs.append((b, products, img))
print(f"{len(jobs)} images to label")


def run(job):
    b, products, img = job
    label, usage = label_image(client, b["name"], products, img["path"])
    path = out_path(b["id"], img["id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": img["id"], "brand": b["id"], "model": VLM_MODEL,
                                **usage, **label.model_dump()}, indent=2, ensure_ascii=False))
    return img["id"]


done = failed = 0
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = {pool.submit(run, j): j for j in jobs}
    for f in as_completed(futures):
        try:
            f.result()
            done += 1
        except Exception as e:
            failed += 1
            print(f"failed {futures[f][2]['id']}: {type(e).__name__}: {str(e)[:120]}")
        if (done + failed) % 25 == 0:
            print(f"  {done + failed}/{len(jobs)}")
print(f"done: {done}, failed: {failed}")