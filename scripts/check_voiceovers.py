import json
from pathlib import Path

from brandads.asr import transcribe_ad, wer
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
    script_text = " ".join(s["voiceover"] for s in rec["script"]["scenes"])
    heard = transcribe_ad([Path(w) for w in vo["wavs"]])
    w = wer(script_text, heard)
    rows.append((name, vo["speed"], w))
    if w > 0.10:
        flagged.append(f"{name}  WER {w:.0%}\n    script: {script_text}\n    heard:  {heard}")
    (Path("data/audio") / name / "timing.json").write_text(json.dumps({**vo, "wer": w, "heard": heard}, indent=2))

print(f"{'ad':<26}{'speed':>7}{'WER':>7}")
for name, speed, w in rows:
    print(f"{name:<26}{speed:>7.2f}{w:>7.0%}")
mean_wer = sum(r[2] for r in rows) / len(rows)
print(f"\nbuilt {len(rows)} voiceovers, mean WER {mean_wer:.1%}; too long: {len(too_long)}; ads with WER > 10%: {len(flagged)}")
for t in too_long:
    print("TOO LONG", t)
for f in flagged:
    print("FLAG", f)