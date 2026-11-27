"""
Settings for the bot.

Every secret (API keys, passwords) comes from ENVIRONMENT VARIABLES, never from
the code. On your PC they are read from a file called `.env` (which is never
uploaded to GitHub). On Render you type them into the "Environment" page.
See `.env.example` for the full list with explanations.
"""
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # load .env if it exists (local development only)


def _str(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _float(name: str, default: float) -> float:
    return float(_str(name, str(default)))


def _int(name: str, default: int) -> int:
    return int(_str(name, str(default)))


def _bool(name: str, default: bool) -> bool:
    return _str(name, "1" if default else "0").lower() in ("1", "true", "yes", "on")


def _kinds(name: str, default: str) -> frozenset:
    return frozenset(k.strip() for k in _str(name, default).split(",")
                     if k.strip() in ("image", "video", "audio", "text"))


@dataclass(frozen=True)
class Settings:
    # Public address of this server, e.g. https://real-or-ai.onrender.com
    public_base_url: str
    # Folder for the database and the temporary media files
    data_dir: Path

    # Which WhatsApp provider to use: "twilio" (now) or "fake" (for tests).
    # Later a "meta" provider can be added in messaging.py.
    messaging_provider: str
    twilio_account_sid: str
    twilio_auth_token: str
    twilio_whatsapp_from: str  # e.g. whatsapp:+14155238886 (the sandbox number)

    # Which detector to use: "sightengine" (real) or "fake" (for tests)
    detector: str
    sightengine_api_user: str
    sightengine_api_secret: str
    sightengine_public: bool    # run for visitors (True) or only for the logged-in owner

    # Engine 2: AI or Not (https://aiornot.com). Its Free and Pro plans are for
    # your OWN use only, so it runs only for the logged-in owner until
    # AIORNOT_PUBLIC=1, which needs the Business plan (it allows showing results to users).
    aiornot_api_key: str
    aiornot_public: bool
    aiornot_kinds: frozenset    # what to send it: image, video, audio, text (Free plan: image, text)
    aiornot_daily_limit: int    # max calls per day (protects the credits)

    # Engine 3: Pangram (photos, video, text incl. Arabic). Its terms license
    # "internal business use", so it runs only for the owner until Pangram agrees in writing.
    pangram_api_key: str
    pangram_public: bool
    pangram_kinds: frozenset
    pangram_daily_limit: int
    pangram_image_model: str    # pangram-image-flash-1 ($0.05) or pangram-image-1 ($0.25)

    # Engine 4: Vosco (voice). Free 1,000 minutes a month, by application. Its terms
    # forbid offering it to others as a service, so it runs only for the owner.
    vosco_api_key: str
    vosco_public: bool
    vosco_kinds: frozenset
    vosco_daily_limit: int

    # Engine 5: Sapling (text, Arabic too). Free trial: 50,000 characters a day. Showing
    # results to users needs a signed agreement with Sapling, so owner-only until then.
    sapling_api_key: str
    sapling_public: bool
    sapling_kinds: frozenset
    sapling_daily_limit: int

    admin_password: str     # password for the /admin page (user name: admin)
    user_id_secret: str     # secret used to turn phone numbers into anonymous IDs
    support_contact: str    # how users can reach a human, e.g. an email address
    operator_name: str      # the person or business running the service (legal pages)

    daily_check_limit: int  # budget guard: max checks per day (Kuwait time)
    per_user_daily_limit: int   # max checks per visitor per day
    free_checks: int            # free checks each visitor gets PER DAY
    pack_price: str             # shown on the "Get more checks" page, e.g. "2"
    pack_checks: int
    sub_price: str
    sub_checks: int
    plan_ops_per_day: int       # detector plan allowance (Sightengine free: 500/day)
    plan_ops_per_month: int     # detector plan allowance (Sightengine free: 2,000/month)
    review_hours: int       # how long media is kept for manual review, then deleted
    max_media_mb: int       # biggest file we accept
    video_frames: int       # how many frames we sample from each video

    ai_threshold: float     # score at or above this => "Likely AI"
    real_threshold: float   # AI score at or below this (and low deepfake) => "Likely real"
    deepfake_real_threshold: float  # deepfake score at or below this counts as "no sign"

    ffmpeg_path: str        # the ffmpeg program (used to grab frames from videos)

    text_min_chars: int     # shortest text we check (AI-text detectors need ~250+ characters)
    text_max_chars: int
    audio_seconds: int      # we check up to this many seconds of a voice recording
    video_api_seconds: int  # video sent whole to an engine is cut to this length (cost)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "bot.db"

    @property
    def media_dir(self) -> Path:
        return self.data_dir / "media"


@lru_cache
def settings() -> Settings:
    """Read all settings once. Tests call `settings.cache_clear()` to re-read."""
    return Settings(
        public_base_url=_str("PUBLIC_BASE_URL", "http://localhost:8000").rstrip("/"),
        data_dir=Path(_str("DATA_DIR", "./data")),
        messaging_provider=_str("MESSAGING_PROVIDER", "twilio").lower(),
        twilio_account_sid=_str("TWILIO_ACCOUNT_SID"),
        twilio_auth_token=_str("TWILIO_AUTH_TOKEN"),
        twilio_whatsapp_from=_str("TWILIO_WHATSAPP_FROM", "whatsapp:+14155238886"),
        detector=_str("DETECTOR", "sightengine").lower(),
        sightengine_api_user=_str("SIGHTENGINE_API_USER"),
        sightengine_api_secret=_str("SIGHTENGINE_API_SECRET"),
        sightengine_public=_bool("SIGHTENGINE_PUBLIC", True),
        aiornot_api_key=_str("AIORNOT_API_KEY"),
        aiornot_public=_bool("AIORNOT_PUBLIC", False),
        aiornot_kinds=_kinds("AIORNOT_KINDS", "image,text"),
        aiornot_daily_limit=_int("AIORNOT_DAILY_LIMIT", 20),
        pangram_api_key=_str("PANGRAM_API_KEY"),
        pangram_public=_bool("PANGRAM_PUBLIC", False),
        pangram_kinds=_kinds("PANGRAM_KINDS", "image,text"),
        pangram_daily_limit=_int("PANGRAM_DAILY_LIMIT", 10),
        pangram_image_model=_str("PANGRAM_IMAGE_MODEL", "pangram-image-flash-1"),
        vosco_api_key=_str("VOSCO_API_KEY"),
        vosco_public=_bool("VOSCO_PUBLIC", False),
        vosco_kinds=_kinds("VOSCO_KINDS", "audio"),
        vosco_daily_limit=_int("VOSCO_DAILY_LIMIT", 30),
        sapling_api_key=_str("SAPLING_API_KEY"),
        sapling_public=_bool("SAPLING_PUBLIC", False),
        sapling_kinds=_kinds("SAPLING_KINDS", "text"),
        sapling_daily_limit=_int("SAPLING_DAILY_LIMIT", 30),
        admin_password=_str("ADMIN_PASSWORD"),
        user_id_secret=_str("USER_ID_SECRET"),
        support_contact=_str("SUPPORT_CONTACT", ""),
        operator_name=_str("OPERATOR_NAME", ""),
        daily_check_limit=_int("DAILY_CHECK_LIMIT", 150),
        per_user_daily_limit=_int("PER_USER_DAILY_LIMIT", 5),
        free_checks=_int("FREE_CHECKS", 3),
        pack_price=_str("PACK_PRICE_KD", "2"),
        pack_checks=_int("PACK_CHECKS", 25),
        sub_price=_str("SUB_PRICE_KD", "2"),
        sub_checks=_int("SUB_CHECKS", 40),
        plan_ops_per_day=_int("PLAN_OPS_PER_DAY", 500),
        plan_ops_per_month=_int("PLAN_OPS_PER_MONTH", 2000),
        review_hours=_int("REVIEW_HOURS", 24),
        max_media_mb=_int("MAX_MEDIA_MB", 16),
        video_frames=_int("VIDEO_FRAMES", 3),
        ai_threshold=_float("AI_THRESHOLD", 0.85),
        real_threshold=_float("REAL_THRESHOLD", 0.15),
        deepfake_real_threshold=_float("DEEPFAKE_REAL_THRESHOLD", 0.4),
        ffmpeg_path=_str("FFMPEG_PATH", "ffmpeg"),
        text_min_chars=_int("TEXT_MIN_CHARS", 250),
        text_max_chars=_int("TEXT_MAX_CHARS", 15000),
        audio_seconds=_int("AUDIO_SECONDS", 60),
        video_api_seconds=_int("VIDEO_API_SECONDS", 30),
    )
