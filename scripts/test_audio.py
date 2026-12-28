import json
from pathlib import Path

from brandads.asr import transcribe, wer
from brandads.audio import build_voiceover
from brandads.script import SCRIPT_MODEL

for name in ["starbucks__nobrief", "chickfila__brief"]:
    rec = json.loads((Path("results/scripts") / SCRIPT_MODEL / "grounded" / f"{name}.json").read_text())
    vo = build_voiceover(rec["script"], Path("data/audio_test") / name)
    print(f"\n=== {name}   speed {vo['speed']}x   scenes {vo['durations']} + 2.0s end card")
    for scene, wav in zip(rec["script"]["scenes"], vo["wavs"]):
        heard = transcribe(Path(wav))
        print(f"  WER {wer(scene['voiceover'], heard):.0%}   script: {scene['voiceover']}")
        print(f"             heard:  {heard}")