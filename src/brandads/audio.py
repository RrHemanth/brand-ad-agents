import re
from pathlib import Path

from brandads.timing import END_CARD_S, MAX_SPEED, PAD_S, TOTAL_S, end_card_seconds, scene_durations
from brandads.voice import synth, wav_seconds

CTA_OVERLAP_MAX = 0.5  # don't speak a CTA that mostly repeats the last line


def word_overlap(a: str, b: str) -> float:
    wa, wb = set(re.findall(r"[a-z0-9']+", a.lower())), set(re.findall(r"[a-z0-9']+", b.lower()))
    return len(wa & wb) / max(len(wa | wb), 1)


def _synth_all(lines: list[str], paths: list[Path], speed: float) -> list[float]:
    return [wav_seconds(synth(t, p, speed)) for t, p in zip(lines, paths)]


def build_voiceover(script: dict, out_dir: Path) -> dict:
    scene_lines = [s["voiceover"] for s in script["scenes"]]
    speak_cta = word_overlap(script["cta"], scene_lines[-1]) <= CTA_OVERLAP_MAX
    lines = scene_lines + ([script["cta"]] if speak_cta else [])
    paths = [out_dir / f"scene_{n}.wav" for n in range(1, len(scene_lines) + 1)]
    paths += [out_dir / "cta.wav"] if speak_cta else []
    n_scenes = len(scene_lines)

    def end_card(secs: list[float]) -> float:
        return end_card_seconds(secs[-1]) if speak_cta else END_CARD_S

    def fits(secs: list[float]) -> bool:
        return sum(v + PAD_S for v in secs[:n_scenes]) <= TOTAL_S - end_card(secs) + 1e-6

    speed = 1.0
    secs = _synth_all(lines, paths, speed)
    while not fits(secs):  # Piper's speed isn't exactly proportional, so nudge until it fits
        room = TOTAL_S - end_card(secs) - PAD_S * n_scenes
        speed = round(min(speed * max(sum(secs[:n_scenes]) / room, 1.01) * 1.01, MAX_SPEED + 0.001), 3)
        if speed > MAX_SPEED:
            raise ValueError(f"voiceover too long even at {MAX_SPEED}x speed ({sum(secs):.1f}s of speech)")
        secs = _synth_all(lines, paths, speed)

    ec = end_card(secs)
    return {"wavs": [str(p) for p in paths[:n_scenes]], "cta_wav": str(paths[-1]) if speak_cta else None,
            "voice_s": secs[:n_scenes], "cta_s": secs[-1] if speak_cta else 0.0, "end_card_s": ec,
            "cta_spoken": speak_cta, "durations": scene_durations(secs[:n_scenes], end_card=ec), "speed": speed}