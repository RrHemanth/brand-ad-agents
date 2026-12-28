import math
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from brandads.music import make_music
from brandads.timing import TOTAL_S

W, H, FPS = 1920, 1080, 30
LEAD_S = 0.15          # tiny pause before each line starts
TEXT_IN_S = 0.35       # text fade + slide-in duration
TEXT_SLIDE_PX = 30
FONT_DIRS = [Path("/System/Library/Fonts/Supplemental"), Path("/Library/Fonts"), Path("/System/Library/Fonts"), Path("/usr/share/fonts/truetype/dejavu")]
FALLBACK_FONT = "Arial Bold.ttf"
SIZES = {"m": 64, "l": 88, "xl": 120}


def font(name: str | None, size: int):
    for candidate in [name, FALLBACK_FONT, "DejaVuSans-Bold.ttf"]:
        if not candidate:
            continue
        for d in FONT_DIRS:
            if (d / candidate).exists():
                return ImageFont.truetype(str(d / candidate), size)
    return ImageFont.load_default(size)


def hex_rgb(h: str | None, default=(30, 30, 30)) -> tuple[int, int, int]:
    try:
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    except Exception:
        return default


def contrast_text(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    luminance = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    return (20, 20, 20) if luminance > 150 else (255, 255, 255)


def background(template: dict, colors: list[str]) -> tuple[int, int, int]:
    kind = template["background"]
    if kind == "white":
        return (255, 255, 255)
    if kind == "black":
        return (12, 12, 12)
    primary = hex_rgb(colors[0]) if colors else (30, 30, 30)
    secondary = hex_rgb(colors[1]) if len(colors) > 1 else primary
    return primary if kind == "brand_primary" else secondary


def wrap(text: str, f, max_w: float) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if f.getlength(trial) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + [cur] if cur else lines


def text_overlay(text: str, template: dict, fg, panel: bool, size: str | None = None, y_offset: int = 0) -> Image.Image:
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if not text:
        return ov
    if template["text_case"] == "upper":
        text = text.upper()
    f = font(template.get("font"), SIZES[size or template["text_size"]])
    lines = wrap(text, f, W * 0.8)
    line_h = f.size * 1.15
    block_h = line_h * len(lines)
    y0 = (H - block_h) / 2 if template["text_position"] == "center" else H - block_h - 110
    y0 += y_offset
    d = ImageDraw.Draw(ov)
    if panel:
        bw, pad = max(f.getlength(line) for line in lines), 40
        d.rounded_rectangle([(W - bw) / 2 - pad, y0 - pad, (W + bw) / 2 + pad, y0 + block_h + pad * 0.6],
                            radius=24, fill=(0, 0, 0, 140))
    for i, line in enumerate(lines):
        d.text((W / 2, y0 + i * line_h), line, font=f, fill=fg, anchor="ma")
    return ov


def animate_in(ov: Image.Image, k: int) -> Image.Image:
    """Fade the overlay in while sliding it up, over the first TEXT_IN_S seconds of a scene."""
    n = max(round(TEXT_IN_S * FPS), 1)
    if k >= n:
        return ov
    p = (k + 1) / n
    p = 1 - (1 - p) ** 3  # ease-out
    shifted = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    shifted.paste(ov, (0, int(TEXT_SLIDE_PX * (1 - p))))
    return Image.blend(Image.new("RGBA", (W, H), (0, 0, 0, 0)), shifted, p)


def motion(kind: str, t: float) -> tuple[float, float]:
    """Return (zoom, horizontal shift as a fraction of the image width) at progress t in [0, 1]."""
    if kind == "slow_zoom":
        return 1 + 0.06 * t, 0.0
    if kind == "zoom_in":
        return 1 + 0.15 * t, 0.0
    if kind == "slow_pan":
        return 1.0, -0.04 + 0.08 * t
    if kind == "bounce":
        return 1.03 + 0.02 * math.sin(2 * math.pi * 2 * t), 0.0
    return 1.0, 0.0


def cover(img: Image.Image, w: int, h: int) -> Image.Image:
    s = max(w / img.width, h / img.height)
    return img.resize((max(w, round(img.width * s)), max(h, round(img.height * s))), Image.LANCZOS)


def scene_frames(image_path: str | None, text: str, n: int, template: dict, bg):
    if image_path:
        base = cover(Image.open(image_path).convert("RGBA").convert("RGB"), int(W * 1.2), int(H * 1.2))
        ov = text_overlay(text, template, (255, 255, 255), panel=True)
        for k in range(n):
            z, dx = motion(template["motion"], k / max(n - 1, 1))
            cw, ch = W / z, H / z
            cx = min(max(base.width / 2 + dx * base.width, cw / 2), base.width - cw / 2)
            cy = base.height / 2
            frame = base.resize((W, H), Image.BILINEAR, box=(cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2))
            yield Image.alpha_composite(frame.convert("RGBA"), animate_in(ov, k)).convert("RGB")
    else:
        ov = text_overlay(text, template, contrast_text(bg), panel=False)
        plain = Image.new("RGBA", (W, H), bg + (255,))
        for k in range(n):
            yield Image.alpha_composite(plain, animate_in(ov, k)).convert("RGB")


def end_card(cta: str, brand_name: str, template: dict, colors: list[str], n: int):
    bg = hex_rgb(colors[0]) if colors else (30, 30, 30)
    fg = contrast_text(bg)
    plain = Image.new("RGBA", (W, H), bg + (255,))
    ov = Image.alpha_composite(text_overlay(cta, {**template, "text_position": "center"}, fg, False),
                               text_overlay(brand_name, {**template, "text_position": "center", "text_case": "none"},
                                            fg, False, "m", 220))
    for k in range(n):
        yield Image.alpha_composite(plain, animate_in(ov, k)).convert("RGB")


def _read_wav(path: str) -> np.ndarray:
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32)


def build_audio(timing: dict, out: Path, template_id: str, peak_db: float = -1.0,
                music_level: float = 0.18, end_music_level: float = 0.35) -> Path:
    with wave.open(timing["wavs"][0]) as w:
        rate = w.getframerate()
    n = int(TOTAL_S * rate)
    voice = np.zeros(n, dtype=np.float32)

    def place(x: np.ndarray, at: float) -> None:
        start = int(at * rate)
        end = min(start + len(x), n)
        voice[start:end] += x[: end - start]

    t = 0.0
    for path, d in zip(timing["wavs"], timing["durations"]):
        place(_read_wav(path), t + LEAD_S)
        t += d
    end_card_start = t
    if timing.get("cta_wav"):
        place(_read_wav(timing["cta_wav"]), t + LEAD_S)

    voice /= np.abs(voice).max() + 1e-9
    # ducking: music drops while the narrator speaks (smoothed voice loudness over ~0.2 s)
    win = int(0.2 * rate)
    loudness = np.convolve(np.abs(voice), np.ones(win) / win, mode="same")
    speaking = np.clip(loudness / (loudness.max() + 1e-9) * 4, 0, 1)
    level = np.full(n, music_level, dtype=np.float32)
    level[int(end_card_start * rate):] = end_music_level
    music = make_music(template_id, TOTAL_S, rate)[:n] * level * (1 - 0.5 * speaking)

    fade = int(0.8 * rate)  # fade the music out over the last 0.8 s
    music[-fade:] *= np.linspace(1, 0, fade)
    track = voice + music
    track *= (32767 * 10 ** (peak_db / 20)) / (np.abs(track).max() + 1e-9)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(track.astype(np.int16).tobytes())
    return out


def render(script: dict, timing: dict, image_paths: dict, template: dict, colors: list[str],
           brand_name: str, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    audio = build_audio(timing, out.with_suffix(".wav"), template["id"])

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ffmpeg, "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-i", str(audio), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "160k", "-shortest", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    bg = background(template, colors)
    trans, m = template["transition"], round(template["transition_s"] * FPS)
    bounds = np.cumsum([0] + timing["durations"])
    prev_last = None
    for i, scene in enumerate(script["scenes"]):
        n = round(bounds[i + 1] * FPS) - round(bounds[i] * FPS)
        last = None
        for k, frame in enumerate(scene_frames(image_paths.get(scene["image_id"]), scene["on_screen_text"], n, template, bg)):
            if prev_last is not None and k < m:
                p = (k + 1) / (m + 1)
                if trans == "fade":
                    frame = Image.blend(prev_last, frame, p)
                elif trans == "slide":
                    canvas = prev_last.copy()
                    canvas.paste(frame, (int(W * (1 - p)), 0))
                    frame = canvas
            proc.stdin.write(frame.tobytes())
            last = frame
        prev_last = last

    n_end = round(TOTAL_S * FPS) - round(bounds[-1] * FPS)
    for frame in end_card(script["cta"], brand_name, template, colors, n_end):
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return out