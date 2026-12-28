import numpy as np

# I - V - vi - IV in C major (C, G, Am, F), one of the most common pop progressions
CHORDS = [[261.63, 329.63, 392.00], [196.00, 246.94, 293.66], [220.00, 261.63, 329.63], [174.61, 220.00, 261.63]]
STYLES = {
    "minimal": {"bpm": 0, "bright": 0.3},
    "warm": {"bpm": 0, "bright": 0.5},
    "fresh": {"bpm": 0, "bright": 0.6},
    "bold": {"bpm": 112, "bright": 0.4},
    "deal": {"bpm": 120, "bright": 0.5},
    "playful": {"bpm": 108, "bright": 0.8},
}


def make_music(template_id: str, seconds: float, rate: int) -> np.ndarray:
    """A soft chord pad (plus a beat for energetic templates), normalized to peak 1.0."""
    style = STYLES.get(template_id, {"bpm": 0, "bright": 0.5})
    n = int(seconds * rate)
    out = np.zeros(n, dtype=np.float32)
    seg = seconds / len(CHORDS)
    fade = 0.5
    for i, chord in enumerate(CHORDS):
        start = int(max(0.0, i * seg - fade) * rate)          # overlap chords for a smooth crossfade
        end = min(int(((i + 1) * seg + fade) * rate), n)
        tt = np.arange(end - start) / rate
        length = (end - start) / rate
        env = np.minimum(1, tt / fade) * np.minimum(1, (length - tt) / fade)
        for f in chord:
            for detune in (0.997, 1.003):                       # two slightly detuned voices = warmer sound
                out[start:end] += 0.15 * np.sin(2 * np.pi * f * detune * tt) * env
            out[start:end] += 0.05 * style["bright"] * np.sin(2 * np.pi * 2 * f * tt) * env
        out[start:end] += 0.2 * np.sin(2 * np.pi * chord[0] / 2 * tt) * env  # bass note
    if style["bpm"]:
        for beat in np.arange(0, seconds, 60 / style["bpm"]):
            s = int(beat * rate)
            tt = np.arange(min(int(0.25 * rate), n - s)) / rate
            out[s:s + len(tt)] += 0.5 * np.sin(2 * np.pi * (55 + 60 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)
    return out / (np.abs(out).max() + 1e-9)