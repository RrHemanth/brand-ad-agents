from brandads.grounding import missing_items, norm


def test_norm_handles_curly_quotes_and_spaces():
    assert norm("Air Jordan 4  “Pink Thunder”") == 'air jordan 4 "pink thunder"'


def test_missing_items():
    label = {"slogan": None, "products": ["Snowman Cookie", "Made Up Latte"], "brief_should_mention": []}
    text = norm("The Sugar Plum Cheese Danish, Snowman Cookie and more")
    assert missing_items(label, text) == ["Made Up Latte"]