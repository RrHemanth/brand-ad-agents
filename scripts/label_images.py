import json
import random
import subprocess
import sys
import termios
import tty
from pathlib import Path

import yaml

KEYS = {"p": "product", "f": "food_drink", "l": "lifestyle", "t": "text_graphic", "g": "logo", "o": "other"}
PER_BRAND = 4
OUT = Path("evals/image_labels.yaml")


def getkey() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


rng = random.Random(0)
sample = []
for b in yaml.safe_load(open("evals/brands.yaml")):
    images = json.loads((Path("data/images") / f"{b['id']}.json").read_text())
    sample += rng.sample(images, min(PER_BRAND, len(images)))

labels = yaml.safe_load(OUT.read_text()) if OUT.exists() else {}
todo = [img for img in sample if img["id"] not in labels]
print("keys: " + "  ".join(f"{k}={v}" for k, v in KEYS.items()) + "   q=quit\n")

for i, img in enumerate(todo, 1):
    viewer = subprocess.Popen(["qlmanage", "-p", img["path"]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[{len(labels) + 1}/{len(sample)}] {img['id']} ... ", end="", flush=True)
    key = ""
    while key not in KEYS and key not in ("q", "\x03"):
        key = getkey().lower()
    viewer.terminate()
    if key in ("q", "\x03"):
        print("stopped (progress saved)")
        break
    labels[img["id"]] = KEYS[key]
    OUT.write_text(yaml.safe_dump(labels, sort_keys=True))
    print(KEYS[key])

print(f"\nlabeled {len(labels)}/{len(sample)}")