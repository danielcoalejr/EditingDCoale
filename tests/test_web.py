import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from shortforge.web import create_app  # noqa: E402

TOKEN = "t" * 24


def test_requires_token_to_start(store):
    with pytest.raises(RuntimeError):
        create_app(store, token="short")


def test_auth_and_upload(store, sample_clip):
    queued = []
    c = TestClient(create_app(store, token=TOKEN, runner=lambda st, jid, **kw: queued.append(jid)))
    assert c.get("/api/jobs").status_code == 401
    assert c.get("/api/jobs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    h = {"Authorization": f"Bearer {TOKEN}"}
    assert c.get("/").status_code == 200
    cfg = c.get("/api/config", headers=h).json()
    assert {b["id"] for b in cfg["brands"]} == {"sideline_summit", "danny_cole"}
    with open(sample_clip, "rb") as fh:
        r = c.post("/api/jobs", headers=h, data={"brand": "danny_cole", "platforms": "tiktok"},
                   files=[("files", ("my clip.mp4", fh, "video/mp4"))])
    res = r.json()["results"][0]
    assert "job_id" in res, res
    assert c.get(f"/api/jobs/{res['job_id']}", headers=h).json()["file"] == "my clip.mp4"
    import time
    for _ in range(50):
        if queued:
            break
        time.sleep(0.05)
    assert queued == [res["job_id"]]
    assert c.get("/api/jobs/../../etc/files/x", headers=h).status_code == 404
    assert c.get(f"/api/jobs/{res['job_id']}/files/..%2Fjob.json", headers=h).status_code in (400, 404)
