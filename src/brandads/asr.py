import re
import unicodedata
import wave
from pathlib import Path

import numpy as np

_model = None
WHISPER_RATE = 16_000
NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty", "forty",
    "fifty", "sixty", "seventy", "eighty", "ninety", "hundred", "thousand", "dollar", "dollars", "percent", "cents",
}


def load_wav_16k(path: Path) -> np.ndarray:
    """Read a 16-bit WAV and resample to 16 kHz mono floats, without PyAV."""
    with wave.open(str(path)) as w:
        rate, channels = w.getframerate(), w.getnchannels()
        raw = w.readframes(w.getnframes())
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    if channels > 1:
        x = x.reshape(-1, channels).mean(axis=1)
    if rate != WHISPER_RATE:
        t_old = np.arange(len(x)) / rate
        t_new = np.arange(int(len(x) * WHISPER_RATE / rate)) / WHISPER_RATE
        x = np.interp(t_new, t_old, x).astype(np.float32)
    return x


def transcribe_ad(paths: list[Path], gap_s: float = 0.3) -> str:
    """Transcribe all scene lines together, so the recognizer gets full context."""
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel("small.en", device="cpu", compute_type="int8")
    gap = np.zeros(int(gap_s * WHISPER_RATE), dtype=np.float32)
    audio = np.concatenate([part for p in paths for part in (load_wav_16k(p), gap)])
    segments, _ = _model.transcribe(audio, beam_size=5)
    return " ".join(s.text.strip() for s in segments)


def words(s: str) -> list[str]:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()  # entrée -> entree
    s = s.lower().replace("-", " ").replace("'", "")
    tokens = re.findall(r"[a-z0-9]+", s)
    return [t for t in tokens if not t.isdigit() and t not in NUMBER_WORDS]  # numbers are written inconsistently


def wer(reference: str, hypothesis: str) -> float:
    r, h = words(reference), words(hypothesis)
    d = list(range(len(h) + 1))  # edit distance, one row at a time
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)