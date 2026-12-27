from brandads.crawl import score_link, select_links
from brandads.crawl import filter_images
from brandads.crawl import looks_blocked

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

def test_filter_images_drops_small_dupes_and_inline():
    imgs = [
        {"src": "https://x.com/hero.jpg", "width": 1600, "height": 900},
        {"src": "https://x.com/hero.jpg", "width": 1600, "height": 900},
        {"src": "https://x.com/icon.png", "width": 32, "height": 32},
        {"src": "data:image/png;base64,AAAA", "width": 800, "height": 800},
    ]
    assert [i["src"] for i in filter_images(imgs)] == ["https://x.com/hero.jpg"]

def test_looks_blocked():
    assert looks_blocked([{"text": "Access Denied"}], 0)
    assert looks_blocked([{"text": "hi"}], 0)
    assert not looks_blocked([{"text": f"line {i}"} for i in range(20)], 12)