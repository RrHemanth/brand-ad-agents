import re
import wave
from pathlib import Path

import numpy as np

_model = None
WHISPER_RATE = 16_000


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


def transcribe(path: Path) -> str:
    global _model
    if _model is None:
        from faster_whisper import WhisperModel
        _model = WhisperModel("base.en", device="cpu", compute_type="int8")
    segments, _ = _model.transcribe(load_wav_16k(path), beam_size=1)
    return " ".join(s.text.strip() for s in segments)


def words(s: str) -> list[str]:
    s = s.lower().replace("’", "'").replace("-", "")  # "e-gift" == "egift"
    return re.findall(r"[a-z0-9']+", s)


def wer(reference: str, hypothesis: str) -> float:
    r, h = words(reference), words(hypothesis)
    d = list(range(len(h) + 1))  # edit distance, one row at a time
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(len(r), 1)