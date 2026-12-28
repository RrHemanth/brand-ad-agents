import pytest

from brandads.asr import wer
from brandads.timing import required_speed, scene_durations


def test_durations_fill_exactly_and_never_cut_voice():
    voice = [2.9, 4.5, 1.0, 1.4]
    d = scene_durations(voice)
    assert abs(sum(d) + 2.0 - 15.0) < 0.05
    assert all(s >= v for s, v in zip(d, voice))


def test_too_long_needs_speedup():
    assert required_speed([2.9, 4.5, 1.0, 1.4]) == 1.0
    assert required_speed([4.0, 4.0, 4.0, 4.0]) > 1.0
    with pytest.raises(ValueError):
        scene_durations([4.0, 4.0, 4.0, 4.0])


def test_wer():
    assert wer("made with real peppermint", "made with real peppermint") == 0
    assert wer("made withreal peppermint", "made with real peppermint") == 2 / 3