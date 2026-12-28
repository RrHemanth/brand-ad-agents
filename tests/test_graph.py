import json

from PIL import Image

from brandads.graph import build_graph, chunk_blocks


def test_chunks_split_at_headings_and_size():
    blocks = [{"tag": "h2", "text": "Holiday treats"}, {"tag": "div", "text": "Snowman Cookie is back."},
              {"tag": "h2", "text": "Gift cards"}, {"tag": "div", "text": "Send an eGift today."}]
    assert chunk_blocks(blocks) == ["Holiday treats Snowman Cookie is back.", "Gift cards Send an eGift today."]
    assert len(chunk_blocks([{"tag": "div", "text": "x" * 300}] * 3, max_chars=500)) == 3


def test_build_graph_links_products(tmp_path):
    home = tmp_path / "home"
    (home / "images").mkdir(parents=True)
    Image.new("RGB", (300, 300)).save(home / "images" / "001.jpg")
    (home / "meta.json").write_text(json.dumps({"title": "T", "final_url": "https://x.com/"}))
    (home / "text.json").write_text(json.dumps([{"tag": "h2", "text": "New Merry Berry Frappuccino®"}]))
    (home / "images.json").write_text(json.dumps([{"file": "001.jpg", "alt": "Merry Berry Frappuccino",
                                                   "width": 300, "height": 300, "top": 0}]))
    profile = {"summary": "s", "slogan": None, "colors": [], "tone": [], "homepage_feature": "f",
               "products": ["Merry Berry Frappuccino"]}

    g = build_graph("x", tmp_path, profile)
    product = "product:x/merry berry frappuccino"
    rels = {g.edges[product, m]["rel"] for m in g.successors(product)}
    assert rels == {"mentioned_in", "depicted_in"}