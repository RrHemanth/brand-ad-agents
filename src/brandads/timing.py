TOTAL_S = 15.0
END_CARD_S = 2.0      # minimum length of the closing card with the CTA
PAD_S = 0.35          # gap after each line
MAX_EXTRA_S = 0.8     # most spare time added to any one scene; the rest goes to the end card
MAX_SPEED = 1.25


def end_card_seconds(cta_s: float) -> float:
    return max(END_CARD_S, cta_s + 0.6)


def required_speed(voice_secs: list[float], total: float = TOTAL_S, end_card: float = END_CARD_S,
                   pad: float = PAD_S) -> float:
    room = total - end_card - pad * len(voice_secs)
    return max(1.0, sum(voice_secs) / room)


def scene_durations(voice_secs: list[float], total: float = TOTAL_S, end_card: float = END_CARD_S,
                    pad: float = PAD_S) -> list[float]:
    room = total - end_card
    need = sum(v + pad for v in voice_secs)
    if need > room + 1e-6:
        raise ValueError(f"voiceover needs {need:.1f}s but only {room:.1f}s available")
    extra = min((room - need) / len(voice_secs), MAX_EXTRA_S)
    return [round(v + pad + extra, 2) for v in voice_secs]