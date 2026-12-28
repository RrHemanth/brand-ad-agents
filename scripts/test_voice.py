import json
import subprocess
from pathlib import Path

from brandads.script import SCRIPT_MODEL
from brandads.voice import synth, wav_seconds

rec = json.loads((Path("results/scripts") / SCRIPT_MODEL / "grounded" / "starbucks__nobrief.json").read_text())
for n, scene in enumerate(rec["script"]["scenes"], 1):
    out = synth(scene["voiceover"], Path(f"data/audio_test/scene_{n}.wav"))
    secs = wav_seconds(out)
    flag = "  <-- longer than the scene" if secs > scene["seconds"] else ""
    print(f"scene {n}: {scene['seconds']}s scene, voice {secs:.1f}s{flag}   \"{scene['voiceover']}\"")
    subprocess.run(["afplay", str(out)])