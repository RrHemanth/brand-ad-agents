import json

from PIL import Image

from brandads.extract import build_content


def make_snapshot(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    Image.new("RGB", (100, 100), "#006242").save(home / "screenshot.png")
    (home / "text.json").write_text(json.dumps([{"tag": "h1", "text": "Holiday flavors are in town"}]))
    (home / "meta.json").write_text(json.dumps({"title": "Test", "final_url": "https://x.com/"}))
    return tmp_path


def types(content):
    return [c["type"] for c in content]


def test_variants_get_the_right_inputs(tmp_path):
    brand = {"id": "x", "name": "X Coffee"}
    snap = make_snapshot(tmp_path)

    memory = build_content(brand, snap, "memory")
    text = build_content(brand, snap, "text")
    full = build_content(brand, snap, "full")

    assert types(memory) == ["text"] and "Holiday flavors" not in memory[0]["text"]
    assert types(text) == ["text"] and "Holiday flavors" in text[0]["text"] and "#006242" in text[0]["text"]
    assert types(full) == ["image", "text"]