import json
from pathlib import Path

from brandads.asr import transcribe, wer
from brandads.audio import build_voiceover
from brandads.script import SCRIPT_MODEL

rows, too_long, flagged = [], [], []
for path in sorted((Path("results/scripts") / SCRIPT_MODEL / "grounded").glob("*.json")):
    rec = json.loads(path.read_text())
    if not rec["script"]:
        continue
    name = path.stem
    try:
        vo = build_voiceover(rec["script"], Path("data/audio") / name)
    except ValueError as e:
        too_long.append(f"{name}: {e}")
        continue
    errs = []
    for scene, wav in zip(rec["script"]["scenes"], vo["wavs"]):
        heard = transcribe(Path(wav))
        w = wer(scene["voiceover"], heard)
        errs.append(w)
        if w > 0.2:
            flagged.append(f"{name}  WER {w:.0%}\n    script: {scene['voiceover']}\n    heard:  {heard}")
    rows.append((name, vo["speed"], sum(errs) / len(errs)))
    (Path("data/audio") / name / "timing.json").write_text(json.dumps(vo, indent=2))

print(f"{'ad':<26}{'speed':>7}{'avg WER':>9}")
for name, speed, w in rows:
    print(f"{name:<26}{speed:>7.2f}{w:>9.0%}")
print(f"\nbuilt {len(rows)} voiceovers; too long: {len(too_long)}; lines with WER > 20%: {len(flagged)}")
for t in too_long:
    print("TOO LONG", t)
for f in flagged:
    print("FLAG", f)