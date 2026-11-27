"""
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


def shrink_if_needed(path: Path, tmp_dir: Path) -> Path:
    """Sightengine accepts images up to 12 MB; make a smaller copy if needed."""
    if path.stat().st_size <= 11 * 1024 * 1024:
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


class FakeDetector:
    """Used in tests and local demos: no API calls, returns fixed scores."""

    def __init__(self, ai: float = 0.5, deepfake: float = 0.05):
        self.ai, self.deepfake = ai, deepfake

    def check(self, path: Path, kind: str, progress=None) -> dict:
        if progress:
            progress(1, 1)
        if kind == "video":
            frames = extract_frames(path, path.parent, 1)  # still exercises ffmpeg
            for f in frames:
                f.unlink(missing_ok=True)
        return {"ai": self.ai, "deepfake": self.deepfake, "frames": 1}


def get_detector():
    s = settings()
    if s.detector == "fake":
        return FakeDetector()
    return SightengineDetector(s.sightengine_api_user, s.sightengine_api_secret)
