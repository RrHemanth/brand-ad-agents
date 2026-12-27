from brandads.crawl import score_link, select_links


def test_bad_words_excluded():
    assert score_link("https://x.com/careers", "Careers") < 0


def test_good_words_score():
    assert score_link("https://x.com/menu", "Menu") > 0


def test_select_links_filters_dedupes_and_ranks():
    links = [
        {"href": "https://www.x.com/", "text": "Home"},
        {"href": "https://www.x.com/privacy", "text": "Privacy Notice"},
        {"href": "https://other.com/shop", "text": "Shop"},
        {"href": "https://www.x.com/about", "text": "About us"},
        {"href": "https://www.x.com/menu", "text": "Menu"},
        {"href": "https://www.x.com/menu/?ref=nav", "text": "Menu"},
    ]
    chosen = select_links(links, "https://www.x.com/")
    assert [c["url"] for c in chosen] == ["https://www.x.com/menu", "https://www.x.com/about"]