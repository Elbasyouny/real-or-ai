"""Tests for the small building blocks: verdict rules, texts, C2PA, detector, frames."""
import httpx
import pytest

from app import c2pa_check, texts
from app.detector import DetectorError, SightengineDetector, extract_frames, video_duration
from app.verdict import decide

NO_C2PA = {"found": False}


# ---------- verdict rules ----------

@pytest.mark.parametrize("ai,df,expected", [
    (0.99, 0.01, ("ai", "ai_generated", "high")),
    (0.90, 0.01, ("ai", "ai_generated", "medium")),
    (0.10, 0.95, ("ai", "deepfake", "high")),
    (0.001, 0.001, ("real", "real", "high")),
    (0.001, 0.20, ("real", "real", "high")),     # the football clip's median after the fix
    (0.10, 0.35, ("real", "real", "medium")),
    (0.50, 0.02, ("unclear", "unclear", None)),
    (0.001, 0.58, ("unclear", "unclear", None)),  # borderline face-swap score
])
def test_decide_scores(ai, df, expected):
    assert decide(NO_C2PA, {"ai": ai, "deepfake": df}) == expected


def test_decide_c2pa_ai_wins_even_if_detector_says_real():
    assert decide({"found": True, "ai": True}, {"ai": 0.01, "deepfake": 0.0}) == ("ai", "ai_c2pa", "high")


def test_decide_detector_failed():
    assert decide(NO_C2PA, None) == ("unclear", "failed", None)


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


def test_sightengine_video_max_ai_and_median_deepfake(mp4, monkeypatch):
    # One borderline deepfake frame (0.58) must not decide the whole video
    scores = iter([(0.1, 0.58), (0.9, 0.09), (0.2, 0.15)])

    def fake_post(url, data, files, timeout):
        ai, df = next(scores)
        return FakeResponse(200, {"status": "success",
                                  "type": {"ai_generated": ai, "deepfake": df}})
    monkeypatch.setattr(httpx, "post", fake_post)
    det = SightengineDetector("u", "s")
    det.MIN_GAP = 0
    out = det.check(mp4, "video")
    assert (out["ai"], out["deepfake"], out["frames"]) == (0.9, 0.15, 3)
    assert out["frame_scores"] == [[0.1, 0.58], [0.9, 0.09], [0.2, 0.15]]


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


def test_animated_gif_checks_only_three_frames(tmp_path, monkeypatch):
    """A 16-frame GIF must cost 3 calls (30 operations), not 16 (160)."""
    from PIL import Image
    frames = [Image.new("RGB", (80, 60), (i * 15, 100, 200 - i * 10)) for i in range(16)]
    gif = tmp_path / "anim.gif"
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=80, loop=0)
    calls = []

    def fake_post(url, data, files, timeout):
        name, f = files["media"]
        calls.append(name)
        return FakeResponse(200, {"status": "success", "request": {"operations": 10},
                                  "type": {"ai_generated": 0.9 if len(calls) == 2 else 0.1, "deepfake": 0.0}})
    monkeypatch.setattr(httpx, "post", fake_post)
    det = SightengineDetector("u", "s")
    det.MIN_GAP = 0
    out = det.check(gif, "image")
    assert len(calls) == 3 and all(n.endswith(".jpg") for n in calls)
    assert out["frames"] == 3 and out["ai"] == 0.9


def test_still_gif_is_one_call(tmp_path, monkeypatch):
    from PIL import Image
    gif = tmp_path / "still.gif"
    Image.new("RGB", (80, 60)).save(gif)
    calls = []
    monkeypatch.setattr(httpx, "post", lambda *a, **k: calls.append(1) or FakeResponse(
        200, {"status": "success", "type": {"ai_generated": 0.1, "deepfake": 0.0}}))
    det = SightengineDetector("u", "s")
    det.MIN_GAP = 0
    assert det.check(gif, "image")["frames"] == 1 and len(calls) == 1
