"""Shared test setup: every test gets a fresh, empty data folder and safe settings."""
import os
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from app.config import settings


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    values = {
        "DATA_DIR": str(tmp_path / "data"),
        "DETECTOR": "fake",
        "MESSAGING_PROVIDER": "fake",
        "ADMIN_PASSWORD": "test-admin-pw",
        "USER_ID_SECRET": "test-secret",
        "SUPPORT_CONTACT": "help@example.com",
        "OPERATOR_NAME": "",
        "DAILY_CHECK_LIMIT": "150",
        "REVIEW_HOURS": "24",
        "MAX_MEDIA_MB": "5",
        "ALLOW_SETUP": "0",
        "ENV_FILE": str(tmp_path / ".env"),
        "SIGHTENGINE_API_USER": "",
        "SIGHTENGINE_API_SECRET": "",
        "SIGHTENGINE_PUBLIC": "1",
        # never use the real keys from .env in tests (no real API calls, no spent credits)
        "AIORNOT_API_KEY": "",
        "AIORNOT_PUBLIC": "0",
        "AIORNOT_KINDS": "image,text",
        "AIORNOT_DAILY_LIMIT": "20",
        "FREE_CHECKS": "3",
        "PANGRAM_API_KEY": "",
        "PANGRAM_PUBLIC": "0",
        "PANGRAM_KINDS": "image,text",
        "VOSCO_API_KEY": "",
        "VOSCO_PUBLIC": "0",
        "VOSCO_KINDS": "audio",
        "SAPLING_API_KEY": "",
        "SAPLING_PUBLIC": "0",
        "SAPLING_KINDS": "text",
    }
    for k, v in values.items():
        monkeypatch.setenv(k, v)
    settings.cache_clear()
    yield tmp_path
    settings.cache_clear()


@pytest.fixture
def jpeg(tmp_path) -> Path:
    p = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 48), (120, 160, 200)).save(p, "JPEG")
    return p


@pytest.fixture
def mp4(tmp_path) -> Path:
    """A 4-second test video made with ffmpeg's built-in test pattern."""
    p = tmp_path / "clip.mp4"
    subprocess.run(
        [os.environ.get("FFMPEG_PATH", "ffmpeg"), "-v", "error", "-f", "lavfi",
         "-i", "testsrc=duration=4:size=160x120:rate=10", "-pix_fmt", "yuv420p", "-y", str(p)],
        check=True, timeout=60,
    )
    return p
