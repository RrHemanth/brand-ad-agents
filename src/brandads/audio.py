from pathlib import Path

from brandads.timing import MAX_SPEED, TOTAL_S, END_CARD_S, PAD_S, scene_durations
from brandads.voice import synth, wav_seconds


def _fits(secs: list[float]) -> bool:
    return sum(s + PAD_S for s in secs) <= TOTAL_S - END_CARD_S + 1e-6


def build_voiceover(script: dict, out_dir: Path) -> dict:
    lines = [s["voiceover"] for s in script["scenes"]]
    paths = [out_dir / f"scene_{n}.wav" for n in range(1, len(lines) + 1)]
    speed = 1.0
    secs = [wav_seconds(synth(t, p, speed)) for t, p in zip(lines, paths)]

    while not _fits(secs):  # Piper's speed isn't exactly proportional, so nudge until it fits
        room = TOTAL_S - END_CARD_S - PAD_S * len(secs)
        speed = round(min(speed * max(sum(secs) / room, 1.01) * 1.01, MAX_SPEED + 0.001), 3)
        if speed > MAX_SPEED:
            raise ValueError(f"voiceover too long even at {MAX_SPEED}x speed ({sum(secs):.1f}s of speech)")
        secs = [wav_seconds(synth(t, p, speed)) for t, p in zip(lines, paths)]

    return {"wavs": [str(p) for p in paths], "voice_s": secs, "durations": scene_durations(secs), "speed": speed}