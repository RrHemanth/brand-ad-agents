import pytest

from brandads.asr import wer
from brandads.timing import END_CARD_S, MAX_EXTRA_S, PAD_S, TOTAL_S, required_speed, scene_durations
from brandads.voice import apply_lexicon


def test_durations_fit_never_cut_voice_and_keep_gaps_short():
    voice = [1.5, 4.5, 1.0, 1.4]
    d = scene_durations(voice)
    assert sum(d) <= TOTAL_S - END_CARD_S + 1e-6
    assert all(v <= s <= v + PAD_S + MAX_EXTRA_S + 1e-6 for s, v in zip(d, voice))


def test_too_long_needs_speedup():
    assert required_speed([2.9, 4.5, 1.0, 1.4]) == 1.0
    assert required_speed([4.0, 4.0, 4.0, 4.0]) > 1.0
    with pytest.raises(ValueError):
        scene_durations([4.0, 4.0, 4.0, 4.0])


def test_wer_ignores_number_formats_accents_and_hyphens():
    assert wer("Save 70 dollars on the entrée", "Save $70 on the entree") == 0
    assert wer("Chick-fil-A pickup", "Chick fil A pickup") == 0
    assert wer("made withreal peppermint", "made with real peppermint") > 0


def test_lexicon_replaces_whole_words_only():
    assert apply_lexicon("Classic Jr. Frosty at IKEA") == "Classic Junior Frosty at eye KEE uh"
    assert apply_lexicon("BLTX") == "BLTX"

from brandads.audio import word_overlap

def test_cta_overlap():
    assert word_overlap("Shop Winter Running Picks today.", "Shop Winter Running Picks at Nike") > 0.5
    assert word_overlap("Order on the app", "Holiday treats are back") < 0.5