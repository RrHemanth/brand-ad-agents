import subprocess
import wave
from pathlib import Path

VOICE_PATH = Path("data/voices/en_US-lessac-medium.onnx")

_voice = None


def wav_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def synth_piper(text: str, out: Path, length_scale: float = 1.0) -> Path:
    global _voice
    try:
        from piper_tts import PiperVoice, SynthesisConfig
    except ImportError:
        from piper import PiperVoice, SynthesisConfig
    if _voice is None:
        _voice = PiperVoice.load(str(VOICE_PATH))
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as wf:
        _voice.synthesize_wav(text, wf, syn_config=SynthesisConfig(length_scale=length_scale))
    return out


def synth_say(text: str, out: Path, rate: int = 185) -> Path:
    """Fallback: the macOS built-in voice."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["say", "-r", str(rate), "-o", str(out), "--data-format=LEI16@22050", text], check=True)
    return out


def synth(text: str, out: Path, speed: float = 1.0) -> Path:
    """speed > 1 talks faster. Uses Piper, falls back to macOS say."""
    try:
        return synth_piper(text, out, length_scale=1 / speed)
    except Exception as e:
        print(f"piper failed ({type(e).__name__}: {e}); falling back to macOS say")
        return synth_say(text, out, rate=int(185 * speed))