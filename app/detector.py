"""
The detection services ("engines"): Engine 1 is Sightengine, Engine 2 is AI or
Not. engines.py decides which ones run for each check.

AI-generation / deepfake detection via the Sightengine API.

- Photos: one API call with two models: "genai" (fully AI-made or AI-edited)
  and "deepfake" (face swaps). Cost: 10 operations.
- Videos: we take a few still frames with ffmpeg (start, middle, end) and check
  each like a photo. Cost: 10 operations per frame. This keeps the cost fixed
  no matter how long the video is.

Sightengine docs: https://sightengine.com/docs/ai-generated-image-detection
                  https://sightengine.com/docs/deepfake-detection
"""
import logging
import re
import statistics
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import httpx

from .config import settings

log = logging.getLogger(__name__)

API_URL = "https://api.sightengine.com/1.0/check.json"


class DetectorError(Exception):
    def __init__(self, message: str, code=None):
        super().__init__(message)
        self.code = code  # Sightengine error code, e.g. 32 = free plan daily limit


# Sightengine codes meaning "your plan's quota is used up" (not a problem with the file)
QUOTA_CODES = {30, 32, 35}


# ---------- video frames ----------

def video_duration(path: Path) -> float | None:
    """Read the video length from ffmpeg's output (e.g. 'Duration: 00:00:12.34')."""
    out = subprocess.run(
        [settings().ffmpeg_path, "-hide_banner", "-i", str(path)],
        capture_output=True, text=True, errors="replace", timeout=30,
    ).stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", out)
    if not m:
        return None
    h, mnt, sec = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + float(sec)


def extract_frames(path: Path, out_dir: Path, count: int) -> list[Path]:
    """Save `count` evenly spaced JPEG frames from the video into out_dir."""
    duration = video_duration(path) or 0.0
    if duration <= 0:
        times = [0.0]
    else:
        # e.g. count=3 -> at 1/6, 3/6 and 5/6 of the video
        times = [duration * (i + 0.5) / count for i in range(count)]
    frames = []
    for i, t in enumerate(times):
        out = out_dir / f"frame{i}.jpg"
        subprocess.run(
            [settings().ffmpeg_path, "-v", "error", "-ss", f"{t:.2f}", "-i", str(path),
             "-frames:v", "1", "-q:v", "2", "-y", str(out)],
            capture_output=True, timeout=60,
        )
        if out.exists() and out.stat().st_size > 0:
            frames.append(out)
    if not frames:
        raise DetectorError("could not read any frames from the video")
    return frames


def shrink_if_needed(path: Path, tmp_dir: Path, limit_mb: float = 11) -> Path:
    """Sightengine accepts images up to 12 MB (AI or Not: 10); make a smaller copy if needed."""
    if path.stat().st_size <= limit_mb * 1024 * 1024:
        return path
    from PIL import Image
    out = tmp_dir / "small.jpg"
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((4096, 4096))
        im.save(out, "JPEG", quality=92)
    return out


def animated_frames(path: Path, out_dir: Path, count: int) -> list[Path] | None:
    """
    For animated GIF / WebP: save `count` evenly spaced frames as JPEGs.
    Sightengine checks EVERY frame of an animated image (a 16-frame GIF costs
    160 operations), so we send a few frames ourselves instead. None = not animated.
    """
    from PIL import Image
    with Image.open(path) as im:
        n = getattr(im, "n_frames", 1)
        if n <= 1:
            return None
        picks = sorted({min(n - 1, int(n * (i + 0.5) / count)) for i in range(count)})
        frames = []
        for k, i in enumerate(picks):
            im.seek(i)
            out = out_dir / f"anim{k}.jpg"
            im.convert("RGB").save(out, "JPEG", quality=92)
            frames.append(out)
    return frames


# ---------- Sightengine ----------

class SightengineDetector:
    # Starter plan allows ~1 request per second, so we space calls out.
    _lock = threading.Lock()
    _last_call = 0.0
    MIN_GAP = 1.1  # seconds

    def __init__(self, api_user: str, api_secret: str):
        if not api_user or not api_secret:
            raise DetectorError("SIGHTENGINE_API_USER / SIGHTENGINE_API_SECRET are not set")
        self.api_user = api_user
        self.api_secret = api_secret

    def _call(self, image: Path) -> dict:
        """One API call for one image. Retries once if Sightengine says 'slow down'."""
        for attempt in range(3):
            with SightengineDetector._lock:
                wait = SightengineDetector._last_call + self.MIN_GAP - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                with image.open("rb") as f:
                    resp = httpx.post(
                        API_URL,
                        data={"models": "genai,deepfake",
                              "api_user": self.api_user, "api_secret": self.api_secret},
                        files={"media": (image.name, f)},
                        timeout=60,
                    )
                SightengineDetector._last_call = time.monotonic()
            try:
                data = resp.json()
            except ValueError:
                data = {}
            if data.get("status") == "success":
                kind = data.get("type") or {}
                try:  # record plan usage (operations) for the budget guard
                    from . import db
                    db.add_api_usage((data.get("request") or {}).get("operations") or 10)
                except Exception:
                    log.warning("Could not record API usage")
                return {
                    "ai": float(kind.get("ai_generated", 0.0)),
                    "deepfake": float(kind.get("deepfake", 0.0)),
                    "operations": (data.get("request") or {}).get("operations"),
                }
            err = data.get("error") or {}
            retryable = resp.status_code >= 500 or err.get("code") == 33  # 33 = throttled
            if retryable and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise DetectorError(
                f"Sightengine error {resp.status_code} {err.get('type')} "
                f"{err.get('code')}: {err.get('message')}",
                code=err.get("code"),
            )
        raise DetectorError("Sightengine: retries exhausted")

    def check(self, path: Path, kind: str, progress=None) -> dict:
        """
        `progress(i, n)` (optional) is called before frame i of n is checked,
        so the result page can show live progress.
        Returns {'ai': 0..1, 'deepfake': 0..1, 'frames': n, 'frame_scores': [...]}.
        For videos: the HIGHEST AI-generated score across frames, and the
        MEDIAN deepfake score (one borderline frame shouldn't decide - a real
        face swap shows on most frames).
        """
        with tempfile.TemporaryDirectory() as tmp:
            if kind == "image":
                frames = animated_frames(path, Path(tmp), settings().video_frames)
                if frames is None:  # a normal photo: one call
                    r = self._call(shrink_if_needed(path, Path(tmp)))
                    return {"ai": r["ai"], "deepfake": r["deepfake"], "frames": 1}
            else:
                frames = extract_frames(path, Path(tmp), settings().video_frames)
            results = []
            for i, f in enumerate(frames, 1):
                if progress:
                    progress(i, len(frames))
                results.append(self._call(f))
        return {
            "ai": max(r["ai"] for r in results),
            "deepfake": statistics.median(r["deepfake"] for r in results),
            "frames": len(results),
            "frame_scores": [[round(r["ai"], 3), round(r["deepfake"], 3)] for r in results],
        }


# ---------- AI or Not (Engine 2) ----------

AIORNOT_URL = "https://api.aiornot.com"


def trim_video(path: Path, out_dir: Path, seconds: int) -> Path:
    """
    A clip of at most `seconds` from the middle of the video. Engines that take
    the whole video charge per second, so this caps the cost of long videos.
    Falls back to the original file if ffmpeg can't cut it.
    """
    duration = video_duration(path) or 0.0
    if duration <= seconds + 1:
        return path
    out = out_dir / f"clip{path.suffix}"
    subprocess.run(
        [settings().ffmpeg_path, "-v", "error", "-ss", f"{(duration - seconds) / 2:.2f}",
         "-i", str(path), "-t", str(seconds), "-c", "copy", "-y", str(out)],
        capture_output=True, timeout=120,
    )
    return out if out.exists() and out.stat().st_size > 0 else path


def audio_for_api(path: Path, out_dir: Path, seconds: int) -> Path:
    """
    Turn any voice note (WhatsApp .opus/.ogg, .m4a, .mp3...) into a plain WAV
    of at most `seconds`, a format every voice detector accepts.
    """
    out = out_dir / "voice.wav"
    subprocess.run(
        [settings().ffmpeg_path, "-v", "error", "-i", str(path), "-t", str(seconds),
         "-vn", "-ac", "1", "-y", str(out)],
        capture_output=True, timeout=120,
    )
    if not out.exists() or out.stat().st_size < 1000:
        raise DetectorError("could not read the audio file")
    return out


def aligned(confidence, detected) -> float:
    """
    'Chance it's AI' from a (confidence, yes/no) pair. The API docs don't say
    whether confidence is for the AI class or for the yes/no answer, so we line
    it up with the yes/no: (0.9, yes) -> 0.9, (0.9, no) -> 0.1, (0.2, no) -> 0.2.
    """
    c = min(1.0, max(0.0, float(confidence)))
    if detected is None:
        return c
    return c if (c >= 0.5) == bool(detected) else 1.0 - c


class AiOrNotDetector:
    """
    https://docs.aiornot.com - image, video, voice and text. Sync endpoints.
    Its plans allow 1-5 requests per second, so calls are spaced out.
    """
    _lock = threading.Lock()
    _last_call = 0.0
    MIN_GAP = 1.0

    def __init__(self, api_key: str):
        if not api_key:
            raise DetectorError("AIORNOT_API_KEY is not set")
        self.api_key = api_key

    def _post(self, path: str, *, files=None, data=None, params=None, timeout: float = 130) -> dict:
        with AiOrNotDetector._lock:
            wait = AiOrNotDetector._last_call + self.MIN_GAP - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            try:
                resp = httpx.post(AIORNOT_URL + path, headers={"Authorization": f"Bearer {self.api_key}"},
                                  files=files, data=data, params=params, timeout=timeout)
            except httpx.HTTPError as exc:
                raise DetectorError(f"AI or Not network error: {exc}") from exc
            finally:
                AiOrNotDetector._last_call = time.monotonic()
        if resp.status_code in (402, 429):  # out of credits / too many requests
            raise DetectorError(f"AI or Not {resp.status_code}: {resp.text[:200]}", code="quota")
        if resp.status_code >= 400:
            raise DetectorError(f"AI or Not {resp.status_code}: {resp.text[:200]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise DetectorError("AI or Not: unreadable reply") from exc

    def check(self, path: Path, kind: str, progress=None) -> dict:
        if progress:
            progress(1, 1)
        s = settings()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            if kind == "text":
                # sent as a multipart form field (the API rejects a url-encoded body)
                j = self._post("/v2/text/sync", files={"text": (None, path.read_text(encoding="utf-8"))},
                               timeout=60)
                t = (j.get("report") or {}).get("ai_text") or {}
                if t.get("confidence") is None:
                    raise DetectorError("AI or Not: no text score in the reply")
                return {"ai": aligned(t["confidence"], t.get("is_detected")), "deepfake": None,
                        "words": (j.get("metadata") or {}).get("word_count")}
            if kind == "audio":
                wav = audio_for_api(path, tmp, s.audio_seconds)
                with wav.open("rb") as f:
                    j = self._post("/v1/reports/voice", files={"file": ("voice.wav", f, "audio/wav")})
                r = j.get("report") or {}
                if r.get("confidence") is None:
                    raise DetectorError("AI or Not: no voice score in the reply")
                verdict = r.get("verdict")
                return {"ai": aligned(r["confidence"], {"ai": True, "human": False}.get(verdict)),
                        "deepfake": None, "engine_verdict": verdict}
            if kind == "video":
                clip = trim_video(path, tmp, s.video_api_seconds)
                with clip.open("rb") as f:
                    j = self._post("/v2/video/sync", files={"video": (clip.name, f)},
                                   params={"only": ["ai_video", "ai_voice", "deepfake_video"]})
                r = j.get("report") or {}
                v = r.get("ai_video") or {}
                if v.get("confidence") is None:
                    raise DetectorError("AI or Not: no video score in the reply")
                dfv, voice = r.get("deepfake_video") or {}, r.get("ai_voice") or {}
                out = {"ai": aligned(v["confidence"], v.get("is_detected")), "deepfake": None,
                       "seconds": (r.get("meta") or {}).get("duration")}
                if dfv.get("confidence") is not None and not dfv.get("no_faces_found"):
                    out["deepfake"] = aligned(dfv["confidence"], dfv.get("is_detected"))
                if voice.get("confidence") is not None:  # a cloned voice in the soundtrack
                    out["ai_voice"] = round(aligned(voice["confidence"], voice.get("is_detected")), 3)
                return out
            # image
            img = shrink_if_needed(path, tmp, limit_mb=9.5)
            with img.open("rb") as f:
                j = self._post("/v2/image/sync", files={"image": (img.name, f)},
                               params={"only": ["ai_generated", "deepfake"]}, timeout=60)
            r = j.get("report") or {}
            g = r.get("ai_generated") or {}
            ai_part = g.get("ai") or {}
            if ai_part.get("confidence") is None:
                raise DetectorError("AI or Not: no image score in the reply")
            out = {"ai": aligned(ai_part["confidence"], ai_part.get("is_detected")), "deepfake": None,
                   "engine_verdict": g.get("verdict")}
            d = r.get("deepfake") or {}
            if d.get("confidence") is not None:
                out["deepfake"] = aligned(d["confidence"], d.get("is_detected"))
            return out


class FakeDetector:
    """Used in tests and local demos: no API calls, returns fixed scores."""

    def __init__(self, ai: float = 0.5, deepfake: float | None = 0.05):
        self.ai, self.deepfake = ai, deepfake

    def check(self, path: Path, kind: str, progress=None) -> dict:
        if progress:
            progress(1, 1)
        if kind == "video":
            frames = extract_frames(path, path.parent, 1)  # still exercises ffmpeg
            for f in frames:
                f.unlink(missing_ok=True)
        if kind in ("audio", "text"):  # these engines give no face-swap score
            return {"ai": self.ai, "deepfake": None, "frames": 1}
        return {"ai": self.ai, "deepfake": self.deepfake, "frames": 1}


def get_detector():
    s = settings()
    if s.detector == "fake":
        return FakeDetector()
    return SightengineDetector(s.sightengine_api_user, s.sightengine_api_secret)


# ---------- Pangram (Engine 3): photos, video, text ----------

PANGRAM_TEXT = "https://text.external-api.pangram.com"
PANGRAM_IMAGE = "https://image.external-api.pangram.com"
PANGRAM_VIDEO = "https://video.external-api.pangram.com"

# Pangram's image labels -> a 0..1 score, used when it gives a label but no number
PANGRAM_LABELS = {"AI Detected": 0.99, "Likely AI": 0.85, "Partially AI": 0.7, "Unsure": 0.5,
                  "Likely No AI": 0.15, "No AI": 0.01}


def _raise_for(resp, who: str) -> None:
    if resp.status_code == 402:  # no credits left
        raise DetectorError(f"{who} 402: out of credits", code="quota")
    if resp.status_code == 429:
        raise DetectorError(f"{who} 429: too many requests", code="quota")
    if resp.status_code >= 400:
        raise DetectorError(f"{who} {resp.status_code}: {resp.text[:200]}")


class PangramDetector:
    """
    https://docs.pangram.com - every check is a task: submit, then poll until done.
    Text: fraction of the text that is AI. Photo: ai_likelihood. Video: fraction of
    the video's duration that is AI. Only successful tasks are billed.
    """
    POLL_GAP = 1.5
    TIMEOUT = 150

    def __init__(self, api_key: str, image_model: str = "pangram-image-flash-1"):
        if not api_key:
            raise DetectorError("PANGRAM_API_KEY is not set")
        self.headers = {"x-api-key": api_key}
        self.image_model = image_model

    def _submit(self, url: str, **kw) -> str:
        try:
            resp = httpx.post(url, headers=self.headers, timeout=120, **kw)
        except httpx.HTTPError as exc:
            raise DetectorError(f"Pangram network error: {exc}") from exc
        _raise_for(resp, "Pangram")
        task = resp.json().get("task_id")
        if not task:
            raise DetectorError("Pangram: no task id in the reply")
        return task

    def _poll(self, url: str) -> dict:
        deadline = time.monotonic() + self.TIMEOUT
        while True:
            try:
                resp = httpx.get(url, headers=self.headers, timeout=30)
            except httpx.HTTPError as exc:
                raise DetectorError(f"Pangram network error: {exc}") from exc
            _raise_for(resp, "Pangram")
            j = resp.json()
            stage = j.get("stage")
            if stage == "STAGE_SUCCESS":
                return j
            if stage == "STAGE_FAILED":
                raise DetectorError(f"Pangram failed: {j.get('headline') or j.get('error')}")
            if time.monotonic() > deadline:
                raise DetectorError("Pangram: timed out waiting for the result")
            time.sleep(self.POLL_GAP)

    def check(self, path: Path, kind: str, progress=None) -> dict:
        if progress:
            progress(1, 1)
        if kind == "text":
            task = self._submit(f"{PANGRAM_TEXT}/task",
                                json={"text": path.read_text(encoding="utf-8"), "model": "pangram-4"})
            j = self._poll(f"{PANGRAM_TEXT}/task/{task}")
            ai = float(j.get("fraction_ai") or 0) + 0.5 * float(j.get("fraction_ai_assisted") or 0)
            return {"ai": min(1.0, ai), "deepfake": None, "engine_verdict": j.get("prediction_short")}
        if kind == "image":
            import base64
            with tempfile.TemporaryDirectory() as tmp:
                img = shrink_if_needed(path, Path(tmp), limit_mb=30)
                b64 = base64.b64encode(img.read_bytes()).decode()
            task = self._submit(f"{PANGRAM_IMAGE}/v1/tasks", json={"image_b64": b64, "model": self.image_model})
            j = self._poll(f"{PANGRAM_IMAGE}/v1/tasks/{task}")
            ai = j.get("ai_likelihood")
            if ai is None:
                ai = PANGRAM_LABELS.get(j.get("prediction"))
            if ai is None:
                raise DetectorError(f"Pangram: no image score ({j.get('prediction')})")
            return {"ai": float(ai), "deepfake": None, "engine_verdict": j.get("prediction"),
                    "source": j.get("detection_source")}
        if kind == "video":
            with tempfile.TemporaryDirectory() as tmp:
                clip = trim_video(path, Path(tmp), settings().video_api_seconds)
                if clip.suffix.lower() not in (".mp4", ".mov", ".webm"):
                    raise DetectorError("Pangram only takes MP4, MOV or WebM videos")
                with clip.open("rb") as f:
                    task = self._submit(f"{PANGRAM_VIDEO}/v1/video/tasks", files={"file": (clip.name, f)})
            j = self._poll(f"{PANGRAM_VIDEO}/v1/video/tasks/{task}")
            ai = float(j.get("fraction_ai") or 0) + 0.5 * float(j.get("fraction_mixed") or 0)
            return {"ai": min(1.0, ai), "deepfake": None, "engine_verdict": j.get("prediction_short")}
        raise DetectorError(f"Pangram can't check {kind}")


# ---------- Vosco (Engine 4): voice ----------

VOSCO_URL = "https://vosco.ai/api/v1"
VOSCO_DONE = {"done", "completed", "complete", "succeeded", "success", "finished"}
VOSCO_FAILED = {"failed", "error", "cancelled", "canceled"}


class VoscoDetector:
    """
    https://vosco.ai/developers - voice analysis: upload the audio, get a job id,
    poll the job. Its docs don't say which way the `synthesis` number points, so we
    go by its own label ("synthetic" or "live") and line the number up with it.
    """
    POLL_GAP = 1.5
    TIMEOUT = 120

    def __init__(self, api_key: str):
        if not api_key:
            raise DetectorError("VOSCO_API_KEY is not set")
        self.headers = {"Authorization": f"Bearer {api_key}"}

    @staticmethod
    def _summary(j: dict) -> dict | None:
        for holder in (j, j.get("result") or {}, j.get("data") or {}):
            if isinstance(holder, dict) and isinstance(holder.get("summary"), dict):
                return holder["summary"]
        return None

    def check(self, path: Path, kind: str, progress=None) -> dict:
        if kind != "audio":
            raise DetectorError(f"Vosco can't check {kind}")
        if progress:
            progress(1, 1)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                wav = audio_for_api(path, Path(tmp), settings().audio_seconds)
                with wav.open("rb") as f:
                    r = httpx.post(f"{VOSCO_URL}/audio/analyze", headers=self.headers,
                                   files={"file": ("voice.wav", f, "audio/wav")}, timeout=60)
            _raise_for(r, "Vosco")
            j = r.json()
            summary = self._summary(j)
            job = j.get("job_id") or j.get("id")
            deadline = time.monotonic() + self.TIMEOUT
            while summary is None:
                if not job:
                    raise DetectorError("Vosco: no job id in the reply")
                if time.monotonic() > deadline:
                    raise DetectorError("Vosco: timed out waiting for the result")
                time.sleep(self.POLL_GAP)
                r = httpx.get(f"{VOSCO_URL}/audio/analyze/jobs/{job}", headers=self.headers, timeout=30)
                _raise_for(r, "Vosco")
                j = r.json()
                status = str(j.get("status") or "").lower()
                if status in VOSCO_FAILED:
                    raise DetectorError(f"Vosco failed: {j.get('error') or status}")
                summary = self._summary(j)
                if summary is None and status in VOSCO_DONE:
                    raise DetectorError("Vosco: finished but no summary in the reply")
        except httpx.HTTPError as exc:
            raise DetectorError(f"Vosco network error: {exc}") from exc
        labels = [str(x).lower() for x in (summary.get("liveness") or [])]
        synthetic = True if "synthetic" in labels else False if "live" in labels else None
        if synthetic is None:
            raise DetectorError(f"Vosco gave no live/synthetic answer ({', '.join(labels) or 'nothing'})")
        score = summary.get("synthesis")
        ai = aligned(score, synthetic) if score is not None else (0.95 if synthetic else 0.05)
        return {"ai": ai, "deepfake": None, "engine_verdict": ",".join(labels), "synthesis": score}


# ---------- Sapling (Engine 5): text ----------

SAPLING_URL = "https://api.sapling.ai/api/v1/aidetect"


class SaplingDetector:
    """
    https://sapling.ai/docs/api/detector/ - one call; `score` is 0 (human) to 1 (AI).
    Free trial: 50,000 characters a day. Supports Arabic (it catches less there).
    """

    def __init__(self, api_key: str):
        if not api_key:
            raise DetectorError("SAPLING_API_KEY is not set")
        self.api_key = api_key

    def check(self, path: Path, kind: str, progress=None) -> dict:
        if kind != "text":
            raise DetectorError(f"Sapling can't check {kind}")
        if progress:
            progress(1, 1)
        try:
            r = httpx.post(SAPLING_URL, json={"key": self.api_key, "text": path.read_text(encoding="utf-8"),
                                              "sent_scores": False}, timeout=60)
        except httpx.HTTPError as exc:
            raise DetectorError(f"Sapling network error: {exc}") from exc
        _raise_for(r, "Sapling")
        j = r.json()
        if j.get("score") is None:
            raise DetectorError(f"Sapling: no score ({j.get('msg') or j.get('verdict')})")
        return {"ai": float(j["score"]), "deepfake": None, "engine_verdict": j.get("verdict"),
                "low_confidence": j.get("low_confidence")}


def trim_borders(path: Path, out_dir: Path) -> Path:
    """
    Cut plain black/white bars off the edges (typical of screenshots of a video
    or a post). Tested on a real screenshot: one engine's AI score went from 5% to
    45% once the bars were gone. Returns the original path if there's nothing to cut.
    """
    from PIL import Image, ImageChops
    try:
        with Image.open(path) as im:
            if getattr(im, "n_frames", 1) > 1:
                return path  # animated: handled frame by frame elsewhere
            rgb = im.convert("RGB")
    except Exception:
        return path
    w, h = rgb.size
    bg = Image.new("RGB", rgb.size, rgb.getpixel((1, 1)))
    box = ImageChops.difference(rgb, bg).convert("L").point(lambda v: 255 if v > 25 else 0).getbbox()
    if not box:
        return path
    left, top, right, bottom = box
    if w - (right - left) < 0.02 * w and h - (bottom - top) < 0.02 * h:
        return path  # no real border
    if right - left < 256 or bottom - top < 256:
        return path  # too little left to check
    out = out_dir / "trimmed.png"  # lossless, so we don't add another round of JPEG blur
    rgb.crop(box).save(out)
    return out
