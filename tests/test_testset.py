"""Tests for the test set: adding examples, running engines, the scoreboard."""
from pathlib import Path

from app import db, testset
from app.detector import FakeDetector
from app.engines import KINDS, Engine
from tests.test_engines import TEXT
from tests.test_web import ADMIN, client, upload, use_detector  # noqa: F401


def csrf_of(page: str) -> str:
    return page.split('name="csrf" value="')[1].split('"')[0]


def fake_engines(monkeypatch, *detectors):
    engs = [Engine(f"fake{i}", f"Fake {i}", i, frozenset(KINDS), True, d) for i, d in enumerate(detectors, 1)]
    monkeypatch.setattr("app.engines.all_engines", lambda: engs)
    return engs


def test_add_text_run_engines_and_score(client, monkeypatch):
    fake_engines(monkeypatch, FakeDetector(0.97), FakeDetector(0.02))
    page = client.get("/admin/testset", auth=ADMIN).text
    assert "Test set" in page and "No examples yet" in page
    csrf = csrf_of(page)
    # permission box is required
    r = client.post("/admin/testset/add", auth=ADMIN, data={"csrf": csrf, "text": TEXT, "truth": "ai"},
                    follow_redirects=False)
    assert "msg=permission" in r.headers["location"] and db.test_items() == []
    client.post("/admin/testset/add", auth=ADMIN, data={"csrf": csrf, "text": TEXT, "truth": "ai",
                                                        "category": "AI text", "permission": "on"})
    client.post("/admin/testset/add", auth=ADMIN, data={"csrf": csrf, "text": TEXT + " Written by me.",
                                                        "truth": "real", "category": "human text", "permission": "on"})
    assert len(db.test_items()) == 2 and len(testset.missing()) == 4
    page = client.get("/admin/testset", auth=ADMIN).text
    assert "Run 4 checks" in page
    client.post("/admin/testset/run", auth=ADMIN, data={"csrf": csrf})  # runs in the background task
    assert testset.missing() == []
    board = {name: (c, acc) for name, c, acc in testset.scoreboard()["text"]}
    c1, acc1 = board["Engine 1 · Fake 1"]   # says AI to everything
    c2, acc2 = board["Engine 2 · Fake 2"]   # says real to everything
    assert (c1["caught"], c1["false_alarm"], acc1) == (1, 1, 50)
    assert (c2["missed"], c2["correct"], acc2) == (1, 1, 50)
    site_c, site_acc = board["Site (all engines combined)"]
    assert site_c["unsure"] == 2  # they disagree every time -> the site says unclear
    page = client.get("/admin/testset", auth=ADMIN).text
    assert "Everything has been checked" in page and "Engine 1 · Fake 1" in page


def test_add_past_check_copies_answers_without_new_calls(client, jpeg, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.97, 0.0), FakeDetector(0.03, 0.0))
    upload(client, jpeg, "image/jpeg")
    rid = db.recent_requests()[0]["id"]
    calls = []

    class Counting:
        def check(self, path, kind, progress=None):
            calls.append(kind)
            return {"ai": 0.5, "deepfake": 0.0}
    fake_engines(monkeypatch, Counting(), Counting())
    page = client.get("/admin", auth=ADMIN).text
    assert "Add to test set" in page
    client.post(f"/admin/testset/from/{rid}", auth=ADMIN,
                data={"csrf": csrf_of(page), "truth": "ai", "category": "AI photo", "permission": "on"})
    item = db.test_item_for_request(rid)
    assert item and item["truth"] == "ai" and Path(item["path"]).exists()
    answers = db.test_results_latest()[item["id"]]
    assert {k: v["label"] for k, v in answers.items()} == {"fake1": "ai", "fake2": "real"}
    assert calls == [] and testset.missing() == []  # nothing new to run, nothing spent
    assert "In the test set" in client.get("/admin", auth=ADMIN).text
    # The test-set copy survives the normal 24-hour deletion of the check's file
    from app import worker
    worker.delete_media(rid)
    assert Path(item["path"]).exists()


def test_delete_example(client, monkeypatch):
    fake_engines(monkeypatch, FakeDetector(0.9))
    item_id = testset.add_text(TEXT, "ai")
    p = Path(db.test_item(item_id)["path"])
    page = client.get("/admin/testset", auth=ADMIN).text
    client.post(f"/admin/testset/{item_id}/delete", auth=ADMIN, data={"csrf": csrf_of(page)})
    assert db.test_item(item_id) is None and not p.exists()


def test_testset_pages_need_login(client):
    from fastapi.testclient import TestClient
    from app.main import app
    anon = TestClient(app)
    assert anon.get("/admin/testset", follow_redirects=False).status_code == 303
    assert anon.post("/admin/testset/run", follow_redirects=False).status_code == 303
