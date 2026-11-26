"""Tests for the small building blocks: verdict rules, texts, C2PA, detector, frames."""
import httpx
import pytest

from app import c2pa_check, texts
from app.detector import DetectorError, SightengineDetector, extract_frames, video_duration
from app.verdict import decide

NO_C2PA = {"found": False}


# ---------- verdict rules ----------

@pytest.mark.parametrize("ai,df,expected", [
    (0.99, 0.01, ("ai", "ai_generated")),
    (0.10, 0.95, ("ai", "deepfake")),
    (0.05, 0.02, ("real", "real")),
    (0.50, 0.02, ("unclear", "unclear")),
    (0.10, 0.40, ("unclear", "unclear")),
])
def test_decide_scores(ai, df, expected):
    assert decide(NO_C2PA, {"ai": ai, "deepfake": df}) == expected


def test_decide_c2pa_ai_wins_even_if_detector_says_real():
    assert decide({"found": True, "ai": True}, {"ai": 0.01, "deepfake": 0.0}) == ("ai", "ai_c2pa")


def test_decide_detector_failed():
    assert decide(NO_C2PA, None) == ("unclear", "failed")


# ---------- texts ----------

def test_detect_lang():
    assert texts.detect_lang("هل هذا حقيقي؟") == "ar"
    assert texts.detect_lang("is this real?") == "en"
    assert texts.detect_lang("👍 123") is None


def test_links_detected():
    assert texts.has_link("https://www.tiktok.com/@x/video/1")
    assert texts.has_link("vm.tiktok.com/abc")
    assert not texts.has_link("is this real")


def test_bilingual_when_language_unknown():
    out = texts.msg("link", None)
    assert "لا يمكننا" in out and "We can't open links" in out


def test_every_text_exists_in_both_languages_and_fits_whatsapp():
    for table in (texts.MESSAGES, texts.REASONS, texts.VERDICTS, texts.UI):
        for key, entry in table.items():
            assert set(entry) == {"ar", "en"}, key
    # Twilio WhatsApp messages are limited to 1600 characters - check the longest case
    longest = texts.result_message(None, "ai", "deepfake", "Some Signer Name", True)
    welcome = texts.msg("welcome", None, privacy_url="https://example.onrender.com/privacy",
                        support="help@example.com")
    assert len(longest) < 1600 and len(welcome) < 1600


# ---------- C2PA ----------

def test_plain_jpeg_has_no_credentials(jpeg):
    info = c2pa_check.read_credentials(jpeg)
    assert info["found"] is False
    assert c2pa_check.short_text(info) == "none"


def test_summarize_ai_manifest():
    store = {
        "active_manifest": "urn:1",
        "validation_state": "Valid",
        "manifests": {"urn:1": {
            "claim_generator_info": [{"name": "ChatGPT"}],
            "signature_info": {"issuer": "OpenAI"},
            "assertions": [{"label": "c2pa.actions.v2", "data": {"actions": [{
                "action": "c2pa.created",
                "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia",
            }]}}],
        }},
    }
    info = c2pa_check.summarize(store)
    assert info == {"found": True, "ai": True, "generator": "ChatGPT", "signer": "OpenAI",
                    "validation": "Valid"}
    assert c2pa_check.display_name(info) == "OpenAI"


def test_summarize_camera_manifest_is_not_ai():
    store = {"active_manifest": "m", "manifests": {"m": {
        "claim_generator": "Leica Camera", "assertions": [{"data": {"actions": [{
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCapture"}]}}]}}}
    assert c2pa_check.summarize(store)["ai"] is False


# ---------- video frames (uses the real ffmpeg) ----------

def test_video_duration_and_frames(mp4, tmp_path):
    assert video_duration(mp4) == pytest.approx(4.0, abs=0.2)
    out = tmp_path / "frames"
    out.mkdir()
    frames = extract_frames(mp4, out, 3)
    assert len(frames) == 3 and all(f.stat().st_size > 0 for f in frames)


def test_extract_frames_from_non_video_fails(jpeg, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(DetectorError):
        extract_frames(bad, tmp_path, 3)


# ---------- Sightengine client (network replaced by fake responses) ----------

class FakeResponse:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


def test_sightengine_parses_scores(jpeg, monkeypatch):
    calls = []

    def fake_post(url, data, files, timeout):
        calls.append(data)
        return FakeResponse(200, {"status": "success", "request": {"operations": 10},
                                  "type": {"ai_generated": 0.97, "deepfake": 0.03}})
    monkeypatch.setattr(httpx, "post", fake_post)
    det = SightengineDetector("u", "s")
    det.MIN_GAP = 0
    assert det.check(jpeg, "image") == {"ai": 0.97, "deepfake": 0.03, "frames": 1}
    assert calls[0]["models"] == "genai,deepfake"


def test_sightengine_video_takes_max_over_frames(mp4, monkeypatch):
    scores = iter([0.1, 0.9, 0.2])

    def fake_post(url, data, files, timeout):
        return FakeResponse(200, {"status": "success",
                                  "type": {"ai_generated": next(scores), "deepfake": 0.0}})
    monkeypatch.setattr(httpx, "post", fake_post)
    det = SightengineDetector("u", "s")
    det.MIN_GAP = 0
    assert det.check(mp4, "video") == {"ai": 0.9, "deepfake": 0.0, "frames": 3}


def test_sightengine_retries_when_throttled_then_reports_errors(jpeg, monkeypatch):
    replies = iter([
        FakeResponse(429, {"status": "failure", "error": {"type": "usage_limit", "code": 33}}),
        FakeResponse(200, {"status": "success", "type": {"ai_generated": 0.2, "deepfake": 0.1}}),
    ])
    monkeypatch.setattr(httpx, "post", lambda *a, **k: next(replies))
    monkeypatch.setattr("app.detector.time.sleep", lambda s: None)
    det = SightengineDetector("u", "s")
    assert det.check(jpeg, "image")["ai"] == 0.2

    monkeypatch.setattr(httpx, "post", lambda *a, **k: FakeResponse(
        401, {"status": "failure", "error": {"type": "credentials_error", "code": 1,
                                             "message": "Incorrect API user or secret"}}))
    with pytest.raises(DetectorError, match="credentials_error"):
        det.check(jpeg, "image")


def test_sightengine_needs_keys():
    with pytest.raises(DetectorError):
        SightengineDetector("", "")
