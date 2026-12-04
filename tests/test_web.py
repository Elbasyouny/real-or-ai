from PIL import Image
"""Tests for the website: upload -> check -> result page, limits, admin, stats, setup."""
import os
import re
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app import db, worker
from app.config import settings
from app.detector import FakeDetector
from app.main import app, LEGAL_UPDATED

ADMIN = ("admin", "test-admin-pw")


@pytest.fixture
def client():
    with TestClient(app) as c:  # "with" runs start-up (creates the tables)
        c.post("/accept", data={"agree": "1", "lang": "en"})
        yield c


def upload(client, path, ctype, lang="en"):
    with path.open("rb") as f:
        return client.post("/check", files={"file": (path.name, f, ctype)},
                           data={"lang": lang},
                           follow_redirects=False)


def use_detector(monkeypatch, *detectors):
    """Run checks with these fake detectors as Engine 1, Engine 2... (no API calls)."""
    from app.engines import KINDS, Engine
    engines = [Engine(f"fake{i}", f"Fake {i}", i, frozenset(KINDS), True, d)
               for i, d in enumerate(detectors, 1)]
    monkeypatch.setattr("app.worker.engines_for", lambda kind, admin, only=None: engines)


def set_scores(monkeypatch, ai, df):
    use_detector(monkeypatch, FakeDetector(ai, df))


def test_home_page_in_both_languages(client):
    assert "Real or AI?" in client.get("/?lang=en").text
    r = client.get("/?lang=ar")
    assert 'dir="rtl"' in r.text and "حقيقي أم ذكاء اصطناعي" in r.text
    # The phone's language is used when nothing was chosen yet
    fresh = TestClient(app)
    assert 'lang="ar"' in fresh.get("/", headers={"Accept-Language": "ar-KW,ar;q=0.9"}).text


def test_image_check_end_to_end(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.97, 0.02)
    r = upload(client, jpeg, "image/jpeg")
    assert r.status_code == 303 and r.headers["location"].startswith("/r/")
    page = client.get(r.headers["location"] + "?lang=en").text
    assert "Likely an AI-made or AI-altered photo" in page and "Confidence: high" in page
    assert "No tool is 100% accurate" in page
    ar = client.get(r.headers["location"] + "?lang=ar").text
    assert "على الأرجح صورة مُولّدة" in ar and "درجة الثقة: عالية" in ar

    row = db.recent_requests()[0]
    assert (row["kind"], row["status"], row["verdict"], row["is_repeat"]) == ("image", "done", "ai", 0)
    assert row["media_path"] and os.path.exists(row["media_path"])  # kept for review
    # Second check by the same visitor is marked as a repeat
    upload(client, jpeg, "image/jpeg")
    assert db.recent_requests()[0]["is_repeat"] == 1
    # ...and both checks are listed on their home page
    assert client.get("/").text.count('href="/r/') == 2


def test_video_check(client, mp4, monkeypatch):
    set_scores(monkeypatch, 0.02, 0.01)
    r = upload(client, mp4, "video/mp4")
    page = client.get(r.headers["location"] + "?lang=en").text
    assert "Likely a real video" in page and "Confidence: high" in page
    assert db.recent_requests()[0]["kind"] == "video"


def test_detector_failure_gives_unclear(client, jpeg, monkeypatch):
    class Broken:
        def check(self, path, kind, progress=None):
            raise RuntimeError("service down")
    use_detector(monkeypatch, Broken())
    r = upload(client, jpeg, "image/jpeg")
    assert "Unclear" in client.get(r.headers["location"] + "?lang=en").text
    row = db.recent_requests()[0]
    assert row["status"] == "failed" and "service down" in row["error"]


def test_consent_and_file_type_and_size_rules(client, jpeg, tmp_path):
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    assert "only check photos" in upload(client, pdf, "application/pdf").text
    big = tmp_path / "big.mp4"
    big.write_bytes(b"0" * (6 * 1024 * 1024))  # MAX_MEDIA_MB is 5 in tests
    r = upload(client, big, "video/mp4")
    assert r.status_code == 400 and "too large" in r.text
    assert not any(settings().media_dir.iterdir())  # nothing left on disk


def test_daily_limit(client, jpeg, monkeypatch):
    monkeypatch.setenv("DAILY_CHECK_LIMIT", "1")
    settings.cache_clear()
    assert upload(client, jpeg, "image/jpeg").status_code == 303
    r = upload(client, jpeg, "image/jpeg")
    assert r.status_code == 400 and "limit of free checks" in r.text


def test_admin_needs_password(client):
    import app.main as m
    m._failed_logins.clear()
    # Not logged in -> sent to the login page (works in every browser, no popup)
    r = client.get("/admin", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/admin/login")
    assert client.get("/admin/media/1", follow_redirects=False).headers["location"].startswith("/admin/login")
    assert client.get("/admin", auth=("admin", "wrong"), follow_redirects=False).status_code == 303
    assert "Admin login" in client.get("/admin/login").text
    # Wrong password
    bad = client.post("/admin/login", data={"password": "nope", "next": "/admin/stats"})
    assert bad.status_code == 401 and "Wrong password" in bad.text
    # Right password -> cookie -> admin pages open, and we land where we wanted to go
    ok = client.post("/admin/login", data={"password": "test-admin-pw", "next": "/admin/stats"},
                     follow_redirects=False)
    assert ok.status_code == 303 and ok.headers["location"] == "/admin/stats"
    assert client.get("/admin").status_code == 200
    assert "came back" in client.get("/admin/stats").text
    # Log out -> locked again
    client.get("/admin/logout")
    assert client.get("/admin", follow_redirects=False).status_code == 303
    # Header login still works for tools/tests
    assert client.get("/admin", auth=ADMIN).status_code == 200
    # Never redirect outside the admin area after login
    evil = client.post("/admin/login", data={"password": "test-admin-pw", "next": "https://evil.example"},
                       follow_redirects=False)
    assert evil.headers["location"] == "/admin"


def test_login_guessing_is_slowed_down(client, monkeypatch):
    import app.main as m
    m._failed_logins.clear()
    monkeypatch.setattr("app.main.time.sleep", lambda s: None)
    for _ in range(10):
        client.post("/admin/login", data={"password": "guess"})
    r = client.post("/admin/login", data={"password": "test-admin-pw"})
    assert r.status_code == 429 and "Too many wrong attempts" in r.text
    m._failed_logins.clear()


def test_admin_review_shows_on_user_page(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.5, 0.1)
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    rid = db.recent_requests()[0]["id"]
    page = client.get("/admin", auth=ADMIN).text
    csrf = re.search(r'name="csrf" value="([^"]+)"', page).group(1)
    assert f"/admin/media/{rid}" in page
    assert client.get(f"/admin/media/{rid}", auth=ADMIN).status_code == 200

    # Without the hidden token the form is rejected
    bad = client.post(f"/admin/review/{rid}", auth=ADMIN, data={"verdict": "ai", "csrf": "x"})
    assert bad.status_code == 403
    ok = client.post(f"/admin/review/{rid}", auth=ADMIN, follow_redirects=False,
                     data={"verdict": "ai", "note": "Found the original: made with Sora.", "csrf": csrf})
    assert ok.status_code == 303
    user_page = client.get(loc + "?lang=en").text
    assert "Update from our review team" in user_page and "made with Sora" in user_page


def test_stats_and_csv(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.97, 0.02)
    upload(client, jpeg, "image/jpeg")
    upload(client, jpeg, "image/jpeg")
    other = TestClient(app)
    other.post("/accept", data={"agree": "1"})
    with jpeg.open("rb") as f:
        other.post("/check", files={"file": ("p.jpg", f, "image/jpeg")}, data={"lang": "en"})
    t = db.totals()
    assert (t["checks"], t["users_with_checks"], t["repeat_users"]) == (3, 2, 1)
    day = db.daily_stats()[0]
    assert (day["checks"], day["users"], day["new_users"], day["returning_users"], day["ai"]) == (3, 2, 2, 1, 3)
    assert "came back" in client.get("/admin/stats", auth=ADMIN).text
    csv_text = client.get("/admin/export.csv", auth=ADMIN).text
    assert csv_text.splitlines()[0].startswith("id,channel,user_id")
    assert len(csv_text.strip().splitlines()) == 4


def test_media_deleted_after_review_window(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.5, 0.1)
    upload(client, jpeg, "image/jpeg")
    row = db.recent_requests()[0]
    path = row["media_path"]
    with db.connect() as c:  # pretend 25 hours have passed
        past = (db.now_utc() - timedelta(hours=1)).isoformat()
        c.execute("UPDATE reviews SET expires_at=?", (past,))
    assert worker.purge_expired() == 1
    assert not os.path.exists(path)
    after = db.recent_requests()[0]
    assert after["media_path"] is None and after["verdict"] == "unclear"  # log kept


def test_privacy_page(client):
    assert "deleted automatically within <b>24 hours</b>" in client.get("/privacy?lang=en").text
    assert "24 ساعة" in client.get("/privacy?lang=ar").text


def test_setup_page_saves_keys_then_switches_off(client, monkeypatch, env):
    monkeypatch.setenv("ALLOW_SETUP", "1")
    monkeypatch.setenv("ADMIN_PASSWORD", "")
    settings.cache_clear()
    assert client.get("/setup").status_code == 200
    short = client.post("/setup", data={"admin_password": "123", "sightengine_api_user": "u",
                                        "sightengine_api_secret": "s"})
    assert short.status_code == 400
    r = client.post("/setup", follow_redirects=False, data={
        "admin_password": "a-good-password", "sightengine_api_user": "user123",
        "sightengine_api_secret": "secret456", "support_contact": "me@example.com"})
    assert r.status_code == 303
    saved = (env / ".env").read_text()
    assert "SIGHTENGINE_API_USER=user123" in saved and "ADMIN_PASSWORD=a-good-password" in saved
    assert settings().detector == "sightengine"
    # Setup is now closed, and the new password works
    assert client.get("/setup", follow_redirects=False).status_code == 303
    assert client.get("/admin", auth=("admin", "a-good-password")).status_code == 200


def test_signed_ai_content_credentials_win(client, jpeg, tmp_path, monkeypatch):
    """A file with real C2PA credentials saying 'AI' is Likely AI even if the detector disagrees."""
    from tests.c2pa_helpers import make_signed_ai_jpeg
    signed = make_signed_ai_jpeg(jpeg, tmp_path / "signed.jpg")
    set_scores(monkeypatch, 0.01, 0.01)  # detector says "real"
    loc = upload(client, signed, "image/jpeg").headers["location"]
    page = client.get(loc + "?lang=en").text
    assert "Content Credentials say it was made with AI (by Test Org)" in page
    row = db.recent_requests()[0]
    assert row["verdict"] == "ai" and row["reason"] == "ai_c2pa" and row["c2pa_found"] == 1


def test_camera_content_credentials_are_reported_but_not_ai(client, jpeg, tmp_path, monkeypatch):
    from tests.c2pa_helpers import make_signed_ai_jpeg
    signed = make_signed_ai_jpeg(jpeg, tmp_path / "cam.jpg", source_type="digitalCapture")
    set_scores(monkeypatch, 0.02, 0.01)
    loc = upload(client, signed, "image/jpeg").headers["location"]
    page = client.get(loc + "?lang=en").text
    assert "Likely a real photo" in page and "contains Content Credentials (by Test Org)" in page


def test_search_buttons_and_image(client, jpeg, mp4, monkeypatch):
    set_scores(monkeypatch, 0.02, 0.01)
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    page = client.get(loc + "?lang=en", headers={"x-forwarded-proto": "https"}).text
    assert "lens.google.com/uploadbyurl?url=https%3A%2F%2Ftestserver%2Fr%2F" in page
    assert "bing.com/images/search" in page
    img = client.get(loc + "/search.jpg")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    # Videos give a still frame
    vloc = upload(client, mp4, "video/mp4").headers["location"]
    vimg = client.get(vloc + "/search.jpg")
    assert vimg.status_code == 200 and vimg.content[:2] == b"\xff\xd8"
    # Unknown token -> nothing
    assert client.get("/r/not-a-token/search.jpg").status_code == 404


def test_search_unavailable_after_media_deleted(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.02, 0.01)
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    client.get(loc + "/search.jpg")  # creates the search copy too
    with db.connect() as c:
        c.execute("UPDATE reviews SET expires_at=?", ((db.now_utc() - timedelta(hours=1)).isoformat(),))
    worker.purge_expired()
    assert not any(settings().media_dir.iterdir())  # media AND search copy deleted
    assert client.get(loc + "/search.jpg").status_code == 404
    assert "search is no longer available" in client.get(loc + "?lang=en").text


def test_old_database_gets_new_columns(env):
    import sqlite3
    settings().data_dir.mkdir(parents=True, exist_ok=True)
    old = sqlite3.connect(settings().db_path)
    old.executescript(db.SCHEMA)  # first-version tables, without the new columns
    old.close()
    db.init()
    with db.connect() as c:
        cols = {r["name"] for r in c.execute("PRAGMA table_info(requests)")}
    assert {"confidence", "frame_scores"} <= cols


def test_save_tips_for_every_app_in_both_languages(client):
    from app import texts
    for _, tip in texts.SAVE_TIPS:
        assert set(tip) == {"ar", "en"}
    en = client.get("/?lang=en").text
    for app_name in ("TikTok", "Instagram", "Snapchat", "YouTube", "Facebook", "WhatsApp", "Screen recording"):
        assert app_name in en
    assert "تسجيل الشاشة" in client.get("/?lang=ar").text


def test_terms_and_privacy_pages(client, monkeypatch):
    en = client.get("/terms?lang=en").text
    for phrase in ("can be wrong", "as is", "Limitation of liability", "State of Kuwait", "Arabic version prevails"):
        assert phrase in en
    assert "دولة الكويت" in client.get("/terms?lang=ar").text
    # Placeholders are shown until the operator name and contact are set...
    assert "[operator name — to be added]" in en and "help@example.com" in en
    monkeypatch.setenv("SUPPORT_CONTACT", "")
    settings.cache_clear()
    assert "[contact email — to be added]" in client.get("/privacy?lang=en").text
    # ...and are replaced (safely escaped) once set
    monkeypatch.setenv("OPERATOR_NAME", "Test <Co>")
    settings.cache_clear()
    page = client.get("/privacy?lang=en").text
    assert "Test &lt;Co&gt;" in page and "[operator name" not in page
    # Footer and upload form link to both pages
    home = client.get("/?lang=en").text
    assert 'href="/terms"' in home and "By uploading, you confirm" in home


def test_user_can_delete_file_now(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.02, 0.01)
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    client.get(loc + "/search.jpg")
    assert "Delete my file now" in client.get(loc + "?lang=en").text
    r = client.post(loc + "/delete", data={"lang": "en"}, follow_redirects=False)
    assert r.status_code == 303
    page = client.get(r.headers["location"]).text
    assert "Your file has been deleted" in page and "Likely a real photo" in page
    assert "Delete my file now" not in page
    assert not any(settings().media_dir.iterdir())
    assert db.recent_requests()[0]["verdict"] == "real"  # anonymous log kept
    assert client.post("/r/nope/delete").status_code == 404


def test_must_accept_terms_before_using(jpeg):
    with TestClient(app) as fresh:
        home = fresh.get("/?lang=en").text
        assert "Before you start" in home and 'action="/accept"' in home and 'action="/check"' not in home
        # Uploading without accepting is refused by the server
        with jpeg.open("rb") as f:
            r = fresh.post("/check", files={"file": ("p.jpg", f, "image/jpeg")}, data={"lang": "en"},
                           follow_redirects=False)
        assert r.status_code == 303 and db.totals()["checks"] == 0
        # Submitting without ticking the box is refused too
        assert fresh.post("/accept", data={"lang": "en"}).status_code == 400
        # After agreeing: upload page, and the acceptance is recorded with its version
        r = fresh.post("/accept", data={"agree": "1", "lang": "en"}, follow_redirects=False)
        assert r.status_code == 303
        assert 'action="/check"' in fresh.get("/?lang=en").text
        with db.connect() as c:
            row = c.execute("SELECT accepted_at, accepted_version FROM users").fetchone()
        assert row["accepted_at"] and row["accepted_version"] == LEGAL_UPDATED
        # Arabic version of the gate
        assert "قبل أن تبدأ" in TestClient(app).get("/?lang=ar").text


def test_live_status_and_meter(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.97, 0.02)
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    token = loc.rsplit("/", 1)[1]
    assert client.get(f"/api/status/{token}").json() == {"status": "done", "stage": "done"}
    assert client.get("/api/status/nope").status_code == 404
    page = client.get(loc + "?lang=en").text
    assert 'data-v="97"' in page and "AI signal strength" in page and "Technical details" in page


def test_quota_used_up_says_try_tomorrow(client, jpeg, monkeypatch):
    from app.detector import DetectorError
    class OutOfQuota:
        def check(self, path, kind, progress=None):
            raise DetectorError("Sightengine error 400 usage_limit 32: daily limit", code=32)
    use_detector(monkeypatch, OutOfQuota())
    loc = upload(client, jpeg, "image/jpeg").headers["location"]
    page = client.get(loc + "?lang=en").text
    assert "free checking capacity is used up" in page and "Unclear" in page


def test_three_free_checks_then_pricing(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.02, 0.01)
    assert "3 of 3 free checks left" in client.get("/?lang=en").text
    for left in (2, 1, 0):
        assert upload(client, jpeg, "image/jpeg").status_code == 303
        if left:
            assert f"{left} of 3 free checks left" in client.get("/?lang=en").text
    home = client.get("/?lang=en").text
    assert "used your 3 free checks" in home and 'href="/pricing"' in home and 'id="go"' not in home
    # A 4th upload is refused and sent to the pricing page (no check is run)
    r = upload(client, jpeg, "image/jpeg")
    assert r.status_code == 303 and r.headers["location"].startswith("/pricing")
    assert db.totals()["checks"] == 4 and db.user_checks_total(db.recent_requests()[0]["user_id"]) == 3
    # A different person still gets their own 3
    other = TestClient(app)
    other.post("/accept", data={"agree": "1"})
    assert "3 of 3 free checks left" in other.get("/?lang=en").text


def test_failed_checks_dont_use_up_free_checks(client, jpeg, monkeypatch):
    class Broken:
        def check(self, path, kind, progress=None):
            raise RuntimeError("down")
    use_detector(monkeypatch, Broken())
    upload(client, jpeg, "image/jpeg")
    assert "3 of 3 free checks left" in client.get("/?lang=en").text


def test_owner_has_no_limit(client, jpeg, monkeypatch):
    set_scores(monkeypatch, 0.02, 0.01)
    client.post("/admin/login", data={"password": "test-admin-pw"})
    for _ in range(5):
        assert upload(client, jpeg, "image/jpeg").headers["location"].startswith("/r/")
    assert "Owner mode: no limit" in client.get("/?lang=en").text


def test_pricing_interest_is_recorded_without_charging(client):
    page = client.get("/pricing?lang=en").text
    assert "2 KD / month" in page and "25 checks" in page and "won't be charged" in page
    assert "card details" in page
    ar = client.get("/pricing?lang=ar").text
    assert "د.ك" in ar and "لن يتم خصم" in ar
    r = client.post("/pricing/interest", follow_redirects=False,
                    data={"plan": "monthly", "price_feel": "fair", "email": "friend@example.com", "lang": "en"})
    assert r.status_code == 303 and "thanks=1" in r.headers["location"]
    assert "nobody has been charged" in client.get(r.headers["location"]).text
    client.post("/pricing/interest", data={"plan": "pack", "email": "not an email"})
    assert client.post("/pricing/interest", data={"plan": "free-money"}).status_code == 400
    summary = db.interest_summary()
    assert (summary["people"], summary["monthly"], summary["pack"], summary["emails"]) == (1, 1, 1, 1)
    admin_page = client.get("/admin", auth=ADMIN).text
    assert "Would people pay?" in admin_page and "friend@example.com" in admin_page

def test_detector_plan_budget_is_enforced(client, jpeg, monkeypatch):
    monkeypatch.setenv("DETECTOR", "sightengine")
    monkeypatch.setenv("SIGHTENGINE_API_USER", "u")
    monkeypatch.setenv("SIGHTENGINE_API_SECRET", "s")
    monkeypatch.setenv("PLAN_OPS_PER_DAY", "20")
    settings.cache_clear()
    db.add_api_usage(15)  # 5 operations left; a photo needs 10
    r = upload(client, jpeg, "image/jpeg")
    assert r.status_code == 400 and "limit of free checks" in r.text
    page = client.get("/admin", auth=ADMIN).text
    assert "<b>15</b> / 20" in page and "0 photos or 0 videos" in page


def test_metadata_evidence_on_result_page(client, tmp_path, monkeypatch):
    from PIL.PngImagePlugin import PngInfo
    from tests.test_meta import _jpeg_with_exif
    set_scores(monkeypatch, 0.02, 0.01)
    loc = upload(client, _jpeg_with_exif(tmp_path / "cam.jpg"), "image/jpeg").headers["location"]
    page = client.get(loc + "?lang=en").text
    assert "Likely a real photo" in page and "taken with: Apple iPhone 15 Pro" in page
    assert "supporting evidence only" in page
    # A Stable Diffusion PNG is Likely AI from metadata alone, even if the detector says real
    p = tmp_path / "sd.png"
    meta = PngInfo(); meta.add_text("parameters", "cat Steps: 20, Sampler: Euler a, Seed: 1")
    Image.new("RGB", (64, 64)).save(p, pnginfo=meta)
    page = client.get(upload(client, p, "image/png").headers["location"] + "?lang=en").text
    assert "hidden details (metadata) name an AI tool: Stable Diffusion settings" in page
    assert 'data-v="100"' in page


def test_every_page_says_beta(client):
    """The site must always say it's in beta, in both languages, on every page."""
    for path in ("/", "/pricing", "/privacy", "/terms"):
        for lang, word in (("en", "Beta"), ("ar", "نسخة تجريبية")):
            page = client.get(path, params={"lang": lang}).text
            assert word in page and 'class="betabar"' in page, (path, lang)
    assert "Beta" in client.get("/admin/login").text  # owner-only page, English only
    client.cookies.clear()  # a brand-new visitor sees the terms gate first: it must say beta too
    assert "Beta" in client.get("/", params={"lang": "en"}).text
