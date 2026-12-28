from brandads.scoring import colors_match, grounding_rate, names_match, recall, slogan_correct


def test_names_match_ignores_symbols_and_extra_words():
    assert names_match("Merry Berry Frappuccino", "New Merry Berry Frappuccino®")
    assert not names_match("Snowman Cookie", "Peppermint Mocha")


def test_colors_match_with_tolerance():
    assert colors_match("#006242", "#016343")
    assert not colors_match("#006242", "#BF0D3F")
    assert not colors_match("#006242", "green")


def test_recall():
    assert recall(["A Latte", "B Cookie"], ["a latte®"], names_match) == 0.5


def test_grounding_rate_catches_made_up_products():
    page = "sugar plum cheese danish snowman cookie"
    assert grounding_rate(["Snowman Cookie", "Pumpkin Spice Latte"], page) == 0.5


def test_slogan_null_handling():
    assert slogan_correct(None, None)
    assert not slogan_correct(None, "Just Do It")
    assert slogan_correct("It's a great day for coffee", "It's a great day for coffee")