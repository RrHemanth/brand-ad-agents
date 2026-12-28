from PIL import Image, ImageDraw

from brandads.images import dhash, filter_images, hamming


def make(path, size, color="white"):
    im = Image.new("RGB", size, color)
    ImageDraw.Draw(im).rectangle([size[0] // 4, size[1] // 4, size[0] // 2, size[1] // 2], fill="black")
    im.save(path)
    return str(path)


def test_resized_copy_has_near_identical_hash(tmp_path):
    a = make(tmp_path / "a.png", (800, 600))
    b = make(tmp_path / "b.png", (400, 300))
    assert hamming(dhash(a), dhash(b)) <= 5


def test_filter_drops_small_thin_and_duplicates(tmp_path):
    images = [
        {"id": "big", "path": make(tmp_path / "big.png", (800, 600))},
        {"id": "copy", "path": make(tmp_path / "copy.png", (400, 300))},
        {"id": "tiny", "path": make(tmp_path / "tiny.png", (100, 100))},
        {"id": "strip", "path": make(tmp_path / "strip.png", (1600, 300))},
    ]
    kept, counts = filter_images(images)
    assert [k["id"] for k in kept] == ["big"]
    assert counts == {"total": 4, "readable": 4, "big_enough": 3, "shape_ok": 2, "unique": 1}