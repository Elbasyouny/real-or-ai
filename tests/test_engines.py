"""Tests for the multi-engine checker: engine panel, voice, text, AI or Not, per-day free checks."""
import os
import subprocess
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import db, engines
from app.config import settings
from app.detector import AiOrNotDetector, DetectorError, FakeDetector, aligned
from app.main import app
from app.verdict import decide_multi
from tests.test_web import ADMIN, client, upload, use_detector  # noqa: F401  (client is a fixture)

NO_C2PA = {"found": False}
TEXT = ("The committee met on Tuesday to review the proposal for the new community garden. "
        "Members discussed the budget, the location near the school, and who would water the "
        "plants during the summer holidays. Most agreed the idea was good, but a few worried "
        "about parking. A final vote is planned for next month after a site visit.")


@pytest.fixture
def voice(tmp_path) -> Path:
    """A 2-second test tone saved as a voice note."""
    p = tmp_path / "note.wav"
    subprocess.run([os.environ.get("FFMPEG_PATH", "ffmpeg"), "-v", "error", "-f", "lavfi",
                    "-i", "sine=frequency=300:duration=2", "-y", str(p)], check=True, timeout=60)
    return p


# ---------- combining engines ----------

def ok(ai, df=None):
    return {"ai": ai, "deepfake": df, "status": "ok"}


@pytest.mark.parametrize("results,expected", [
    ([ok(0.97), ok(0.91)], ("ai", "engines_ai_all", "high")),
    ([ok(0.02, 0.01), ok(0.05)], ("real", "engines_real_all", "high")),
    ([ok(0.97), ok(0.02)], ("unclear", "disagree", None)),
    ([ok(0.97), ok(0.5)], ("ai", "engines_ai", "medium")),
    ([ok(0.02), ok(0.5)], ("real", "engines_real", "medium")),
    ([ok(0.97), ok(0.5), ok(0.5)], ("unclear", "unclear", None)),
    ([ok(0.10, 0.95), ok(0.9)], ("ai", "engines_ai_all", "high")),       # deepfake counts as AI
    ([ok(0.97), {"ai": None, "status": "error"}], ("ai", "ai_generated", "high")),  # one answered
    ([{"ai": None, "status": "busy"}, {"ai": None, "status": "busy"}], ("unclear", "busy", None)),
    ([{"ai": None, "status": "error"}], ("unclear", "failed", None)),
])
def test_decide_multi(results, expected):
    assert decide_multi(NO_C2PA, results) == expected


def test_decide_multi_provenance_wins_and_text_is_never_high():
    assert decide_multi({"found": True, "ai": True}, [ok(0.01), ok(0.02)])[1] == "ai_c2pa"
    assert decide_multi(NO_C2PA, [ok(0.99), ok(0.98)], kind="text") == ("ai", "engines_ai_all", "medium")
    assert decide_multi(NO_C2PA, [ok(0.01)], kind="audio") == ("real", "real_plain", "high")


# ---------- the result page ----------

def test_two_engines_agree_and_names_stay_hidden(client, jpeg, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.97, 0.02), FakeDetector(0.93, 0.01))
    page = client.get(upload(client, jpeg, "image/jpeg").headers["location"] + "?lang=en").text
    assert "Every detection engine that checked it found strong signs of AI" in page
    assert "Engine 1" in page and "Engine 2" in page and "Engines: 2 · AI: 2" in page
    assert "AI signal: 97%" in page and "AI signal: 93%" in page
    assert "Fake 1" not in page and "Fake 2" not in page  # company names never reach visitors
    rows = db.engine_results_for([db.recent_requests()[0]["id"]])
    assert [r["label"] for r in next(iter(rows.values()))] == ["ai", "ai"]
    # The admin page shows which engine answered what
    admin = client.get("/admin", auth=ADMIN).text
    assert "fake1" in admin and "fake2" in admin


def test_engines_disagree_gives_unclear(client, jpeg, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.97, 0.02), FakeDetector(0.03, 0.02))
    page = client.get(upload(client, jpeg, "image/jpeg").headers["location"] + "?lang=en").text
    assert "Unclear" in page and "The detection engines disagree" in page


def test_one_engine_failing_doesnt_stop_the_other(client, jpeg, monkeypatch):
    class Broken:
        def check(self, path, kind, progress=None):
            raise RuntimeError("engine down")
    use_detector(monkeypatch, Broken(), FakeDetector(0.02, 0.01))
    page = client.get(upload(client, jpeg, "image/jpeg").headers["location"] + "?lang=en").text
    assert "Likely a real photo" in page and "check it this time" in page
    row = db.recent_requests()[0]
    assert row["status"] == "done" and "engine down" in row["error"]


# ---------- voice and text ----------

def test_voice_check(client, voice, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.03))
    r = upload(client, voice, "audio/wav")
    page = client.get(r.headers["location"] + "?lang=en").text
    assert "Likely a real human voice" in page and "found no signs of AI generation" in page
    assert "Search for the original" not in page  # reverse image search is for photos/videos
    assert db.recent_requests()[0]["kind"] == "audio"
    assert client.get(r.headers["location"] + "/search.jpg").status_code == 404
    ar = client.get(r.headers["location"] + "?lang=ar").text
    assert "على الأرجح صوت بشري حقيقي" in ar


def test_whatsapp_voice_note_is_recognised(client, voice, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.03))
    # WhatsApp shares voice notes as .opus files, often without a proper type
    opus = voice.with_name("PTT-20261127-WA0001.opus")
    opus.write_bytes(voice.read_bytes())
    r = upload(client, opus, "application/octet-stream")
    assert r.status_code == 303 and db.recent_requests()[0]["kind"] == "audio"


def test_text_check(client, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.99))
    r = client.post("/check", data={"text": TEXT, "lang": "en"}, follow_redirects=False)
    assert r.status_code == 303
    page = client.get(r.headers["location"] + "?lang=en").text
    assert "Likely written by AI" in page and "Confidence: medium" in page  # text is never "high"
    assert "Never use the result alone to accuse anyone" in page
    assert "community garden" in page  # the user sees what was checked
    row = db.recent_requests()[0]
    assert row["kind"] == "text" and row["media_path"].endswith(".txt")
    assert Path(row["media_path"]).read_text(encoding="utf-8") == TEXT
    # Deleting removes the saved text too
    client.post(r.headers["location"] + "/delete", data={"lang": "en"})
    assert not Path(row["media_path"]).exists()


def test_text_too_short_keeps_what_was_typed(client):
    r = client.post("/check", data={"text": "Is this AI?", "lang": "en"})
    assert r.status_code == 400 and "too short" in r.text and "Is this AI?" in r.text
    assert 'data-start="text"' in r.text  # the Text tab stays open


def test_voice_and_text_need_an_engine(client, voice, monkeypatch):
    # Real mode with only Sightengine (photos/videos): voice and text are "coming soon"
    monkeypatch.setenv("DETECTOR", "sightengine")
    monkeypatch.setenv("SIGHTENGINE_API_USER", "u")
    monkeypatch.setenv("SIGHTENGINE_API_SECRET", "s")
    settings.cache_clear()
    home = client.get("/?lang=en").text
    assert home.count('class="soon"') == 2
    r = upload(client, voice, "audio/wav")
    assert r.status_code == 400 and "available yet" in r.text
    assert db.recent_requests()[0]["status"] == "unavailable"
    assert "3 of 3 free checks left" in client.get("/?lang=en").text  # didn't use a free check


def test_visitors_only_get_engines_their_terms_allow(monkeypatch):
    monkeypatch.setenv("DETECTOR", "sightengine")
    monkeypatch.setenv("SIGHTENGINE_API_USER", "u")
    monkeypatch.setenv("SIGHTENGINE_API_SECRET", "s")
    monkeypatch.setenv("AIORNOT_API_KEY", "k")
    settings.cache_clear()
    assert [e.vendor for e in engines.for_check("image", admin=False)] == ["Sightengine"]
    assert [e.vendor for e in engines.for_check("image", admin=True)] == ["Sightengine", "AI or Not"]
    assert engines.available_kinds(False)["text"] is False and engines.available_kinds(True)["text"] is True
    monkeypatch.setenv("AIORNOT_PUBLIC", "1")  # e.g. after moving to the Business plan
    settings.cache_clear()
    assert len(engines.for_check("image", admin=False)) == 2


# ---------- free checks renew every day ----------

def test_free_checks_renew_the_next_day(client, jpeg, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.02, 0.01))
    for _ in range(3):
        upload(client, jpeg, "image/jpeg")
    assert "used your 3 free checks for today" in client.get("/?lang=en").text
    with db.connect() as c:  # pretend those checks were yesterday
        c.execute("UPDATE requests SET day='2000-01-01'")
    assert "3 of 3 free checks left today" in client.get("/?lang=en").text


# ---------- admin: engines page ----------

def test_admin_can_add_an_engine_key(client, env):
    page = client.get("/admin/engines", auth=ADMIN).text
    assert "AI or Not" in page and "not added yet" in page
    csrf = page.split('name="csrf" value="')[1].split('"')[0]
    r = client.post("/admin/engines", auth=ADMIN, follow_redirects=False,
                    data={"csrf": csrf, "aiornot_api_key": "secret-key-123", "aiornot_image": "on",
                          "aiornot_text": "on", "aiornot_daily_limit": "15", "sightengine_public": "on"})
    assert r.status_code == 303
    s = settings()
    assert s.aiornot_api_key == "secret-key-123" and s.aiornot_kinds == {"image", "text"}
    assert s.aiornot_daily_limit == 15 and s.aiornot_public is False
    assert "AIORNOT_API_KEY=secret-key-123" in (env / ".env").read_text()
    assert "secret-key-123" not in client.get("/admin/engines", auth=ADMIN).text  # never shown back
    assert client.post("/admin/engines", auth=ADMIN, data={"csrf": "wrong"}).status_code == 403


# ---------- the AI or Not client (network replaced by fake replies) ----------

class Reply:
    def __init__(self, status, data):
        self.status_code, self._data, self.text = status, data, str(data)

    def json(self):
        return self._data


@pytest.fixture
def aiornot(monkeypatch):
    calls = []

    def answer(replies):
        it = iter(replies)

        def fake_post(url, headers=None, files=None, data=None, params=None, timeout=None):
            calls.append({"url": url, "headers": headers, "files": files, "data": data, "params": params})
            return next(it)
        monkeypatch.setattr(httpx, "post", fake_post)
        det = AiOrNotDetector("key-1")
        det.MIN_GAP = 0
        return det
    answer.calls = calls
    return answer


def test_aligned_scores():
    assert aligned(0.9, True) == 0.9 and aligned(0.2, False) == 0.2
    assert aligned(0.9, False) == pytest.approx(0.1) and aligned(0.7, None) == 0.7


def test_aiornot_image(aiornot, jpeg):
    det = aiornot([Reply(200, {"report": {
        "ai_generated": {"verdict": "ai", "ai": {"is_detected": True, "confidence": 0.96},
                         "human": {"is_detected": False, "confidence": 0.04}},
        "deepfake": {"is_detected": False, "confidence": 0.03}}})])
    out = det.check(jpeg, "image")
    assert out["ai"] == 0.96 and out["deepfake"] == 0.03 and out["engine_verdict"] == "ai"
    call = aiornot.calls[0]
    assert call["url"].endswith("/v2/image/sync") and call["headers"]["Authorization"] == "Bearer key-1"
    assert "image" in call["files"] and call["params"]["only"] == ["ai_generated", "deepfake"]


def test_aiornot_text(aiornot, tmp_path):
    t = tmp_path / "t.txt"
    t.write_text(TEXT, encoding="utf-8")
    det = aiornot([Reply(200, {"report": {"ai_text": {"confidence": 0.12, "is_detected": False}},
                               "metadata": {"word_count": 60}})])
    out = det.check(t, "text")
    assert out["ai"] == 0.12 and out["words"] == 60
    assert aiornot.calls[0]["files"] == {"text": (None, TEXT)} and aiornot.calls[0]["url"].endswith("/v2/text/sync")


def test_aiornot_voice_converts_to_wav(aiornot, voice):
    opus = voice.with_name("note.m4a")
    subprocess.run([os.environ.get("FFMPEG_PATH", "ffmpeg"), "-v", "error", "-i", str(voice),
                    "-y", str(opus)], check=True, timeout=60)
    det = aiornot([Reply(200, {"report": {"verdict": "human", "confidence": 0.93}})])
    out = det.check(opus, "audio")
    assert out["ai"] == pytest.approx(0.07) and out["engine_verdict"] == "human"
    name, _f, ctype = aiornot.calls[0]["files"]["file"]
    assert name == "voice.wav" and ctype == "audio/wav"


def test_aiornot_video(aiornot, mp4):
    det = aiornot([Reply(200, {"report": {
        "ai_video": {"is_detected": True, "confidence": 0.91},
        "ai_voice": {"is_detected": True, "confidence": 0.88},
        "deepfake_video": {"is_detected": False, "confidence": 0.1, "no_faces_found": False},
        "meta": {"duration": 4}}})])
    out = det.check(mp4, "video")
    assert out["ai"] == 0.91 and out["deepfake"] == 0.1 and out["ai_voice"] == 0.88
    assert aiornot.calls[0]["params"]["only"] == ["ai_video", "ai_voice", "deepfake_video"]


def test_aiornot_out_of_credits_is_quota(aiornot, jpeg):
    det = aiornot([Reply(402, {"detail": "Insufficient credits"})])
    with pytest.raises(DetectorError) as e:
        det.check(jpeg, "image")
    assert e.value.code == "quota"


def test_long_video_is_cut_before_sending(tmp_path, monkeypatch):
    from app.detector import trim_video
    p = tmp_path / "long.mp4"
    subprocess.run([os.environ.get("FFMPEG_PATH", "ffmpeg"), "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=12:size=160x120:rate=10", "-pix_fmt", "yuv420p",
                    "-y", str(p)], check=True, timeout=60)
    from app.detector import video_duration
    clip = trim_video(p, tmp_path, 5)
    assert clip != p and video_duration(clip) <= 6.5
    assert trim_video(p, tmp_path, 30) == p  # short enough: sent as it is


# ---------- Engine 3: Pangram (submit a task, then poll) ----------

@pytest.fixture
def pangram(monkeypatch):
    from app.detector import PangramDetector
    sent, polled = [], []

    def run(submit_reply, poll_replies):
        polls = iter(poll_replies)

        def fake_post(url, headers=None, timeout=None, **kw):
            sent.append({"url": url, "headers": headers, **kw})
            return submit_reply

        def fake_get(url, headers=None, timeout=None):
            polled.append(url)
            return next(polls)
        monkeypatch.setattr(httpx, "post", fake_post)
        monkeypatch.setattr(httpx, "get", fake_get)
        det = PangramDetector("pg-key")
        det.POLL_GAP = 0
        return det
    run.sent, run.polled = sent, polled
    return run


def test_pangram_text(pangram, tmp_path):
    t = tmp_path / "t.txt"
    t.write_text(TEXT, encoding="utf-8")
    det = pangram(Reply(200, {"task_id": "t1"}), [
        Reply(200, {"task_id": "t1", "stage": "STAGE_PREPROCESSING"}),
        Reply(200, {"stage": "STAGE_SUCCESS", "fraction_ai": 0.8, "fraction_ai_assisted": 0.2,
                    "fraction_human": 0.0, "prediction_short": "AI"})])
    out = det.check(t, "text")
    assert out["ai"] == pytest.approx(0.9) and out["engine_verdict"] == "AI"
    assert pangram.sent[0]["url"].endswith("text.external-api.pangram.com/task")
    assert pangram.sent[0]["headers"] == {"x-api-key": "pg-key"}
    assert pangram.sent[0]["json"] == {"text": TEXT, "model": "pangram-4"}
    assert pangram.polled == ["https://text.external-api.pangram.com/task/t1"] * 2


def test_pangram_image(pangram, jpeg):
    import base64
    det = pangram(Reply(202, {"task_id": "i1"}), [
        Reply(200, {"stage": "STAGE_SUCCESS", "prediction": "AI Detected", "ai_likelihood": 0.97,
                    "detection_source": "model"})])
    out = det.check(jpeg, "image")
    assert out["ai"] == 0.97 and out["engine_verdict"] == "AI Detected"
    body = pangram.sent[0]["json"]
    assert body["model"] == "pangram-image-flash-1" and base64.b64decode(body["image_b64"]) == jpeg.read_bytes()


def test_pangram_image_label_only_and_failure(pangram, jpeg):
    det = pangram(Reply(202, {"task_id": "i2"}), [
        Reply(200, {"stage": "STAGE_SUCCESS", "prediction": "Likely No AI", "ai_likelihood": None})])
    assert det.check(jpeg, "image")["ai"] == 0.15
    det = pangram(Reply(202, {"task_id": "i3"}), [Reply(200, {"stage": "STAGE_FAILED", "error": {"error": "bad image"}})])
    with pytest.raises(DetectorError, match="bad image"):
        det.check(jpeg, "image")
    det = pangram(Reply(402, {"error": {"error_code": "insufficient_credits"}}), [])
    with pytest.raises(DetectorError) as e:
        det.check(jpeg, "image")
    assert e.value.code == "quota"


def test_pangram_video(pangram, mp4):
    det = pangram(Reply(202, {"task_id": "v1"}), [
        Reply(200, {"stage": "STAGE_VIDEO_INFERENCE"}),
        Reply(200, {"stage": "STAGE_SUCCESS", "fraction_ai": 0.6, "fraction_mixed": 0.2,
                    "fraction_human": 0.2, "prediction_short": "ai"})])
    out = det.check(mp4, "video")
    assert out["ai"] == pytest.approx(0.7)
    assert pangram.sent[0]["url"].endswith("/v1/video/tasks") and "file" in pangram.sent[0]["files"]


# ---------- Engine 4: Vosco (voice) and Engine 5: Sapling (text) ----------

@pytest.mark.parametrize("summary,expected", [
    ({"liveness": ["synthetic"], "synthesis": 0.97}, 0.97),   # label says AI, number agrees
    ({"liveness": ["live"], "synthesis": 0.97}, 0.03),        # their docs' example: live voice
    ({"liveness": ["live"], "synthesis": 0.04}, 0.04),
    ({"liveness": ["synthetic"]}, 0.95),                       # label only
])
def test_vosco_voice_follows_its_own_label(monkeypatch, voice, summary, expected):
    from app.detector import VoscoDetector
    sent = []
    polls = iter([Reply(200, {"status": "processing"}), Reply(200, {"status": "done", "summary": summary})])

    def fake_post(url, headers=None, files=None, timeout=None):
        sent.append((url, headers, files["file"][0], files["file"][2]))
        return Reply(202, {"job_id": "j1"})
    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", lambda url, headers=None, timeout=None: next(polls))
    det = VoscoDetector("vk")
    det.POLL_GAP = 0
    out = det.check(voice, "audio")
    assert out["ai"] == pytest.approx(expected)
    assert sent[0] == ("https://vosco.ai/api/v1/audio/analyze", {"Authorization": "Bearer vk"},
                       "voice.wav", "audio/wav")


def test_vosco_without_a_label_is_an_error(monkeypatch, voice):
    from app.detector import VoscoDetector
    monkeypatch.setattr(httpx, "post", lambda *a, **k: Reply(200, {"summary": {"liveness": ["insufficient_quality"]}}))
    with pytest.raises(DetectorError, match="no live/synthetic answer"):
        VoscoDetector("vk").check(voice, "audio")


def test_sapling_text(monkeypatch, tmp_path):
    from app.detector import SaplingDetector
    t = tmp_path / "t.txt"
    t.write_text(TEXT, encoding="utf-8")
    sent = []

    def fake_post(url, json=None, timeout=None):
        sent.append((url, json))
        return Reply(200, {"score": 0.81, "verdict": "ai", "low_confidence": False})
    monkeypatch.setattr(httpx, "post", fake_post)
    out = SaplingDetector("sk").check(t, "text")
    assert out["ai"] == 0.81 and out["engine_verdict"] == "ai"
    assert sent[0] == ("https://api.sapling.ai/api/v1/aidetect", {"key": "sk", "text": TEXT, "sent_scores": False})
    monkeypatch.setattr(httpx, "post", lambda *a, **k: Reply(402, {"msg": "Daily limit", "retry_after": 3600}))
    with pytest.raises(DetectorError) as e:
        SaplingDetector("sk").check(t, "text")
    assert e.value.code == "quota"


def test_three_engines_per_section_for_the_owner(monkeypatch):
    for k, v in {"DETECTOR": "sightengine", "SIGHTENGINE_API_USER": "u", "SIGHTENGINE_API_SECRET": "s",
                 "AIORNOT_API_KEY": "a", "AIORNOT_KINDS": "image,video,audio,text",
                 "PANGRAM_API_KEY": "p", "PANGRAM_KINDS": "image,video,text", "VOSCO_API_KEY": "v",
                 "SAPLING_API_KEY": "sa"}.items():
        monkeypatch.setenv(k, v)
    settings.cache_clear()
    owner = {k: [e.number for e in engines.for_check(k, admin=True)] for k in engines.KINDS}
    assert owner == {"image": [1, 2, 3], "video": [1, 2, 3], "audio": [2, 4], "text": [2, 3, 5]}
    visitors = {k: [e.number for e in engines.for_check(k, admin=False)] for k in engines.KINDS}
    assert visitors == {"image": [1], "video": [1], "audio": [], "text": []}


def test_admin_engines_page_lists_every_engine(client):
    page = client.get("/admin/engines", auth=ADMIN).text
    for name in ("Engine 2 · AI or Not", "Engine 3 · Pangram", "Engine 4 · Vosco", "Engine 5 · Sapling"):
        assert name in page
    csrf = page.split('name="csrf" value="')[1].split('"')[0]
    client.post("/admin/engines", auth=ADMIN, data={"csrf": csrf, "pangram_api_key": "pg-1",
                                                    "pangram_image": "on", "pangram_video": "on",
                                                    "pangram_daily_limit": "5", "vosco_audio": "on",
                                                    "sapling_api_key": "sap-1", "sapling_text": "on"})
    s = settings()
    assert s.pangram_api_key == "pg-1" and s.pangram_kinds == {"image", "video"} and s.pangram_daily_limit == 5
    assert s.vosco_api_key == "" and s.vosco_kinds == {"audio"}
    assert s.sapling_api_key == "sap-1" and s.sapling_kinds == {"text"}


# ---------- private tester links ----------

def _real_mode_with_owner_only_engine(monkeypatch):
    for k, v in {"DETECTOR": "sightengine", "SIGHTENGINE_API_USER": "u", "SIGHTENGINE_API_SECRET": "s",
                 "AIORNOT_API_KEY": "a", "AIORNOT_KINDS": "image,video,audio,text"}.items():
        monkeypatch.setenv(k, v)
    settings.cache_clear()


def test_tester_link_gives_every_engine_then_switches_off(client, monkeypatch, tmp_path):
    _real_mode_with_owner_only_engine(monkeypatch)
    runs = []
    monkeypatch.setattr("app.worker.process", lambda rid, path, kind, phone=None, admin=False, **kw: runs.append((kind, admin)))
    token = db.add_tester("brother", hours=24, max_checks=2)

    brother = TestClient(app)
    brother.post("/accept", data={"agree": "1", "lang": "en"})
    assert 'class="soon"' in brother.get("/?lang=en").text            # before: voice/text are "soon"
    r = brother.get(f"/t/{token}", follow_redirects=False)
    assert r.status_code == 303
    home = brother.get("/?lang=en").text
    assert "Tester mode" in home and "AI or Not" in home and "2 test checks left" in home
    assert 'class="soon"' not in home                                # every tab works for the tester
    for _ in range(2):
        assert brother.post("/check", data={"text": TEXT, "lang": "en"}, follow_redirects=False).status_code == 303
    assert runs == [("text", True), ("text", True)]                  # checked with every engine
    assert db.recent_requests()[0]["status"] == "processing"
    with db.connect() as c:
        c.execute("UPDATE requests SET status='done'")
    # Checks used up: back to a normal visitor (Sightengine only; no text engine)
    home = brother.get("/?lang=en").text
    assert "Tester mode" not in home and 'class="soon"' in home
    assert brother.post("/check", data={"text": TEXT, "lang": "en"}).status_code == 400


def test_tester_link_expiry_and_turn_off(client):
    token = db.add_tester("x", hours=1, max_checks=5)
    with db.connect() as c:
        c.execute("UPDATE testers SET expires_at='2000-01-01T00:00:00+00:00'")
    r = TestClient(app).get(f"/t/{token}?lang=en")
    assert r.status_code == 410 and "expired" in r.text
    token2 = db.add_tester("y", hours=24, max_checks=5)
    assert db.active_tester(token2)
    page = client.get("/admin", auth=ADMIN).text
    assert f"/t/{token2}" in page and "active" in page
    tid = db.list_testers()[0]["id"]
    csrf = page.split('name="csrf" value="')[1].split('"')[0]
    client.post(f"/admin/testers/{tid}/revoke", auth=ADMIN, data={"csrf": csrf})
    assert db.active_tester(token2) is None


def test_admin_creates_a_tester_link(client):
    page = client.get("/admin", auth=ADMIN).text
    csrf = page.split('name="csrf" value="')[1].split('"')[0]
    assert client.post("/admin/testers", auth=ADMIN, data={"csrf": "bad"}).status_code == 403
    client.post("/admin/testers", auth=ADMIN, data={"csrf": csrf, "name": "my brother", "hours": "48", "checks": "15"})
    t = db.list_testers()[0]
    assert (t["name"], t["max_checks"], t["live"]) == ("my brother", 15, True)


# ---------- screenshots are never called "real" ----------

def _iphone_screenshot(path):
    from PIL import Image
    im = Image.new("RGB", (128, 160), (40, 40, 40))
    exif = Image.Exif()
    exif[306] = "2026:11:27 20:55:24"
    exif[0x8769] = {37510: b"ASCII\x00\x00\x00Screenshot"}  # what iPhones write
    im.save(path, "JPEG", exif=exif)
    return path


def test_iphone_screenshot_is_spotted(tmp_path):
    from app import meta_check
    info = meta_check.read_metadata(_iphone_screenshot(tmp_path / "s.jpg"), "image")
    assert info["screenshot"] is True and "SCREENSHOT" in meta_check.short_text(info)
    assert decide_multi(NO_C2PA, [ok(0.001, 0.001), ok(0.05)], info) == ("unclear", "screenshot", None)
    assert decide_multi(NO_C2PA, [ok(0.97), ok(0.95)], info)[0] == "ai"  # AI traces that survived still count


def test_screenshot_result_page(client, tmp_path, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.001, 0.001), FakeDetector(0.05, 0.0))
    page = client.get(upload(client, _iphone_screenshot(tmp_path / "IMG_1.jpg"), "image/jpeg")
                      .headers["location"] + "?lang=en").text
    assert "screenshots can hide them" in page and "This is a screenshot" in page and "Likely a real photo" not in page
    # Android-style file name, no EXIF at all
    from PIL import Image
    p = tmp_path / "Screenshot_20261127-205524.png"
    Image.new("RGB", (100, 100)).save(p)
    page = client.get(upload(client, p, "image/png").headers["location"] + "?lang=en").text
    assert "This is a screenshot" in page
    # ...and when engines do find AI in a screenshot, the verdict stays AI with a note
    use_detector(monkeypatch, FakeDetector(0.97, 0.0), FakeDetector(0.93, 0.0))
    page = client.get(upload(client, _iphone_screenshot(tmp_path / "IMG_2.jpg"), "image/jpeg")
                      .headers["location"] + "?lang=en").text
    assert "strong signs of AI" in page and "results are less reliable" in page


def test_screenshot_bars_are_cut_before_the_engines(client, tmp_path, monkeypatch):
    from PIL import Image
    seen = []

    class Spy:
        def check(self, path, kind, progress=None):
            with Image.open(path) as im:
                seen.append(im.size)
            return {"ai": 0.5, "deepfake": 0.0}
    use_detector(monkeypatch, Spy())
    shot = Image.new("RGB", (600, 900), (0, 0, 0))
    shot.paste(Image.new("RGB", (600, 700), (180, 140, 90)), (0, 100))  # content between black bars
    p = tmp_path / "shot.jpg"
    shot.save(p, quality=95)
    loc = upload(client, p, "image/jpeg").headers["location"]
    assert seen and abs(seen[0][1] - 700) <= 4 and seen[0][0] == 600
    review = db.get_review(db.get_by_token(loc.split("/r/")[1])["id"])
    with Image.open(review["media_path"]) as kept:
        assert kept.size == (600, 900)  # the original is kept as it was
    # a normal photo is sent as it is
    seen.clear()
    upload(client, _iphone_screenshot(tmp_path / "plain.jpg"), "image/jpeg")
    assert seen == [(128, 160)]


# ---------- text: partly-AI texts and engines that aren't sure ----------

def low(ai):
    return {"ai": ai, "deepfake": None, "status": "ok", "extra": {"low_confidence": True}}


def test_partly_ai_text_and_low_confidence_votes():
    # The brother's test: human start and end, ChatGPT middle, 45 words
    assert decide_multi(NO_C2PA, [ok(0.13), ok(0.999), low(0.006)], {"chars": 255}, kind="text") == \
        ("unclear", "partly_ai_text", None)
    # A low-confidence answer is "not sure", not a vote
    assert decide_multi(NO_C2PA, [ok(0.97), low(0.01)]) == ("ai", "engines_ai", "medium")
    # Disagreement without a very strong AI signal stays a plain disagreement
    assert decide_multi(NO_C2PA, [ok(0.9), ok(0.05)], kind="text")[1] == "disagree"


def test_partly_ai_text_page(client, monkeypatch):
    class Sure:
        def check(self, path, kind, progress=None):
            return {"ai": 0.999, "deepfake": None}

    class LowConf:
        def check(self, path, kind, progress=None):
            return {"ai": 0.006, "deepfake": None, "low_confidence": True}
    use_detector(monkeypatch, FakeDetector(0.13), Sure(), LowConf())
    short = ("I wnat to play in the basketball league team because since i was young I have always enjoyed "
             "watching and playing basketball. I want to improve my skills, challenge myself, and experience "
             "playing as part of a team. And thats why I love playing basketball.")
    r = client.post("/check", data={"text": short, "lang": "en"}, follow_redirects=False)
    page = client.get(r.headers["location"] + "?lang=en").text
    assert "Possibly partly written by AI" in page and "writes part of a text" in page
    assert "This text is short" in page


def test_tester_link_limited_to_some_engines(client, monkeypatch):
    for k, v in {"DETECTOR": "sightengine", "SIGHTENGINE_API_USER": "u", "SIGHTENGINE_API_SECRET": "s",
                 "AIORNOT_API_KEY": "a", "AIORNOT_KINDS": "image,video,audio,text",
                 "PANGRAM_API_KEY": "p", "PANGRAM_KINDS": "image,text"}.items():
        monkeypatch.setenv(k, v)
    settings.cache_clear()
    runs = []
    monkeypatch.setattr("app.worker.process", lambda *a, **kw: runs.append(kw.get("only")))
    token = db.add_tester("friend", hours=24, max_checks=5, engines=["sightengine", "pangram"])
    friend = TestClient(app)
    friend.post("/accept", data={"agree": "1", "lang": "en"})
    friend.get(f"/t/{token}")
    home = friend.get("/?lang=en").text
    assert "Pangram" in home and "AI or Not" not in home       # only the engines this link uses are named
    assert home.count('class="soon"') == 1                       # voice: no engine in this link
    assert friend.post("/check", data={"text": TEXT, "lang": "en"}, follow_redirects=False).status_code == 303
    assert runs == [{"sightengine", "pangram"}]
    assert [e.vendor for e in engines.for_check("image", True, {"sightengine", "pangram"})] == ["Sightengine", "Pangram"]
    assert engines.for_check("audio", True, {"sightengine", "pangram"}) == []


def test_group_link_has_a_limit_per_person(client, monkeypatch):
    monkeypatch.setattr("app.worker.process", lambda *a, **kw: None)
    token = db.add_tester("group", hours=24, max_checks=60, per_person=2)
    people = []
    for _ in range(2):
        p = TestClient(app)
        p.post("/accept", data={"agree": "1", "lang": "en"})
        p.get(f"/t/{token}")
        people.append(p)
    a, b = people
    assert "2 test checks left" in a.get("/?lang=en").text
    for _ in range(2):
        a.post("/check", data={"text": TEXT, "lang": "en"}, follow_redirects=False)
    assert "Tester mode" not in a.get("/?lang=en").text       # A used their 2: a normal visitor again
    assert "2 test checks left" in b.get("/?lang=en").text    # B still has their own 2
    # the admin form accepts an empty per-person box
    page = client.get("/admin", auth=ADMIN).text
    csrf = page.split('name="csrf" value="')[1].split('"')[0]
    r = client.post("/admin/testers", auth=ADMIN, data={"csrf": csrf, "name": "x", "hours": "24", "checks": "5",
                                                        "per_person": ""}, follow_redirects=False)
    assert r.status_code == 303 and db.list_testers()[0]["per_person"] is None


# ---------- "did we get it right?" ----------

def test_feedback_from_the_person_who_checked(client, jpeg, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.02, 0.01), FakeDetector(0.03, 0.0))   # we say: real
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    token = loc.split("/r/")[1]
    page = client.get(loc + "?lang=en").text
    assert "Did we get it right?" in page and "Real, but edited with AI" in page
    # They say it was AI-edited, and allow keeping the file
    client.post(f"/r/{token}/feedback", data={"truth": "partly_ai", "comment": "AI room app on Instagram",
                                               "keep": "on", "lang": "en"})
    page = client.get(loc + "?lang=en").text
    assert "we got this one wrong" in page
    rid = db.get_by_token(token)["id"]
    fb = db.get_feedback(rid)
    assert (fb["truth"], fb["keep_file"], fb["comment"]) == ("partly_ai", 1, "AI room app on Instagram")
    item = db.test_item_for_request(rid)
    assert item and item["truth"] == "partly_ai" and item["category"] == "from users"
    # The admin page sums it up, per engine too
    admin = client.get("/admin", auth=ADMIN).text
    assert "What people said" in admin and "wrong 1" in admin and "AI room app on Instagram" in admin
    # Someone else who opens the same link can't answer for them
    other = TestClient(app)
    other.post("/accept", data={"agree": "1", "lang": "en"})
    assert "Did we get it right?" not in other.get(loc + "?lang=en").text
    assert other.post(f"/r/{token}/feedback", data={"truth": "real"}).status_code == 404


def test_feedback_without_keeping_the_file(client, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.99))
    loc = client.post("/check", data={"text": TEXT, "lang": "en"}, follow_redirects=False).headers["location"]
    token = loc.split("/r/")[1]
    client.post(f"/r/{token}/feedback", data={"truth": "ai", "lang": "en"})
    assert "Our result matched" in client.get(loc + "?lang=en").text
    assert db.test_item_for_request(db.get_by_token(token)["id"]) is None   # not kept: no box ticked


def test_screenshot_headline(client, tmp_path, monkeypatch):
    use_detector(monkeypatch, FakeDetector(0.001, 0.001))
    from PIL import Image
    p = tmp_path / "Screenshot_1.png"
    Image.new("RGB", (300, 300), (90, 90, 90)).save(p)
    page = client.get(upload(client, p, "image/png").headers["location"] + "?lang=en").text
    assert "No AI signs found, but screenshots can hide them" in page
