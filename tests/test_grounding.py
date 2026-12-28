from brandads.grounding import ground_slogan, missing_items, norm


def test_norm_handles_curly_quotes_and_spaces():
    assert norm("Air Jordan 4  “Pink Thunder”") == 'air jordan 4 "pink thunder"'


def test_missing_items():
    label = {"slogan": None, "products": ["Snowman Cookie", "Made Up Latte"], "brief_should_mention": []}
    text = norm("The Sugar Plum Cheese Danish, Snowman Cookie and more")
    assert missing_items(label, text) == ["Made Up Latte"]


def test_ground_slogan_drops_slogans_not_on_page():
    page = norm("Winter running picks. Shop Nike Running.")
    guarded, dropped = ground_slogan({"slogan": "Just Do It", "products": []}, page)
    assert guarded["slogan"] is None and dropped

    page = norm("It's a great day for coffee. Start an order.")
    kept, dropped = ground_slogan({"slogan": "It's a great day for coffee", "products": []}, page)
    assert kept["slogan"] == "It's a great day for coffee" and not dropped