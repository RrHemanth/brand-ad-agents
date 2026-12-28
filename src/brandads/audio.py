from pathlib import Path

from brandads.timing import MAX_SPEED, required_speed, scene_durations
from brandads.voice import synth, wav_seconds


def build_voiceover(script: dict, out_dir: Path) -> dict:
    lines = [s["voiceover"] for s in script["scenes"]]
    paths = [out_dir / f"scene_{n}.wav" for n in range(1, len(lines) + 1)]
    secs = [wav_seconds(synth(t, p)) for t, p in zip(lines, paths)]

    speed = required_speed(secs)
    if speed > MAX_SPEED:
        raise ValueError(f"voiceover too long: needs {speed:.2f}x speed (max {MAX_SPEED}x)")
    if speed > 1.0:
        speed = round(speed * 1.02, 3)  # small safety margin
        secs = [wav_seconds(synth(t, p, speed=speed)) for t, p in zip(lines, paths)]

    return {"wavs": [str(p) for p in paths], "voice_s": secs,
            "durations": scene_durations(secs), "speed": speed}