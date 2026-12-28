from fastapi.testclient import TestClient

from brandads.api import app

client = TestClient(app)  # not used as a context manager, so startup (model loading) doesn't run


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_unknown_job_is_404():
    assert client.get("/ads/doesnotexist").status_code == 404


def test_invalid_url_is_rejected():
    assert client.post("/ads", json={"url": "not a url", "name": "X"}).status_code == 422