"""
Which detection engines run for a check.

Visitors only ever see "Engine 1", "Engine 2"... never the company names: some
companies don't allow their name, or comparisons with others, to be shown.
The admin pages show who is who.

An engine runs for visitors only when its `public` switch is on, and that switch
must match what the company's plan allows. Otherwise it runs only for the
logged-in owner's own checks, which counts as our own internal testing.

  Engine 1  Sightengine  photo, video        visitors: yes (its terms allow it)
  Engine 2  AI or Not    photo, video, voice, text
                         visitors: only on its Business plan (AIORNOT_PUBLIC=1)
  Engine 3  Pangram      photo, video, text (Arabic too)
                         visitors: only with Pangram's written OK (license is "internal business use")
  Engine 4  Vosco        voice (free 1,000 min/month, by application)
                         visitors: no (its terms forbid offering it to others as a service)
  Engine 5  Sapling      text (Arabic too; free trial 50,000 characters a day)
                         visitors: only with a signed agreement with Sapling
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from . import db
from .config import settings
from .detector import (AiOrNotDetector, FakeDetector, PangramDetector, SaplingDetector,
                       SightengineDetector, VoscoDetector)

KINDS = ("image", "video", "audio", "text")


# ---------- Sightengine plan budget (counted in its "operations") ----------

def cost_of(kind: str) -> int:
    """Sightengine operations one check uses: 10 per image (2 models x 5)."""
    return 10 * (settings().video_frames if kind == "video" else 1)


def budget() -> dict:
    """How much of the Sightengine plan is used/left today and this month."""
    s = settings()
    today = db.kuwait_day()
    used_day, used_month = db.ops_used(today), db.ops_used(today[:7])
    left = max(0, min(s.plan_ops_per_day - used_day, s.plan_ops_per_month - used_month))
    return {"used_day": used_day, "used_month": used_month, "left": left,
            "photos_left": left // cost_of("image"), "videos_left": left // cost_of("video"),
            "per_day": s.plan_ops_per_day, "per_month": s.plan_ops_per_month}


# ---------- engines ----------

@dataclass
class Engine:
    key: str              # internal id, saved in the log (never shown to visitors)
    vendor: str           # company name (admin pages only)
    number: int           # public name: "Engine <number>"
    kinds: frozenset      # what it checks: image, video, audio, text
    public: bool          # runs for visitors (True) or only for the owner (False)
    client: object        # has .check(path, kind, progress) -> {"ai": 0..1, "deepfake": 0..1|None, ...}
    daily_limit: int | None = None

    def check(self, path: Path, kind: str, progress=None) -> dict:
        return self.client.check(path, kind, progress=progress)

    def allows(self, cost_kind: str) -> bool:
        """Is there plan budget left for one more check today?"""
        if self.key == "sightengine":
            return budget()["left"] >= cost_of(cost_kind)
        if self.daily_limit is not None:
            return db.engine_checks_today(self.key) < self.daily_limit
        return True


@lru_cache(maxsize=4)
def _sightengine(user: str, secret: str) -> SightengineDetector:
    return SightengineDetector(user, secret)


@lru_cache(maxsize=4)
def _aiornot(key: str) -> AiOrNotDetector:
    return AiOrNotDetector(key)


# Engines 2-4 work the same way: one API key, on/off for visitors, which kinds, a daily cap.
# (env prefix, vendor, number, kinds it can do, how to make the client, where to get a key)
KEYED = [
    ("aiornot", "AI or Not", 2, ("image", "video", "audio", "text"),
     lambda s: _aiornot(s.aiornot_api_key),
     "aiornot.com → Dashboard → API", "Free and Pro: your own use only. Business ($100/mo) allows visitors."),
    ("pangram", "Pangram", 3, ("image", "video", "text"),
     lambda s: PangramDetector(s.pangram_api_key, s.pangram_image_model),
     "pangram.com → Developers → buy API credits ($5+) → API key",
     "License is internal use: visitors only after Pangram agrees in writing. "
     "Prices: photo $0.05, text $0.05 per 100 words, video $0.05 per second (we send 30 s max)."),
    ("vosco", "Vosco", 4, ("audio",),
     lambda s: VoscoDetector(s.vosco_api_key),
     "vosco.ai/developers → Get API key (short application form; reply within a day)",
     "Free 1,000 minutes a month. Your own testing only: its terms forbid offering it to others."),
    ("sapling", "Sapling", 5, ("text",),
     lambda s: SaplingDetector(s.sapling_api_key),
     "sapling.ai → sign up (free, no card) → API settings → generate key",
     "Free trial: 50,000 characters a day. Visitors only after a signed agreement with Sapling."),
]


# What each company requires before its engine may run for visitors
PUBLIC_NEEDS = {
    "aiornot": "AI or Not's Business plan ($100/month)",
    "pangram": "Pangram's written permission",
    "vosco": "Vosco's written permission",
    "sapling": "a signed agreement with Sapling",
}


def all_engines() -> list[Engine]:
    """Every engine that has its API key set, Engine 1 first."""
    s = settings()
    if s.detector == "fake":  # tests and demos: no API calls
        return [Engine("fake", "Test engine", 1, frozenset(KINDS), True, FakeDetector())]
    out = []
    if s.sightengine_api_user and s.sightengine_api_secret:
        out.append(Engine("sightengine", "Sightengine", 1, frozenset({"image", "video"}),
                          s.sightengine_public,
                          _sightengine(s.sightengine_api_user, s.sightengine_api_secret)))
    for prefix, vendor, number, supports, make, _how, _note in KEYED:
        if getattr(s, f"{prefix}_api_key"):
            kinds = frozenset(getattr(s, f"{prefix}_kinds")) & frozenset(supports)
            out.append(Engine(prefix, vendor, number, kinds, getattr(s, f"{prefix}_public"),
                              make(s), daily_limit=getattr(s, f"{prefix}_daily_limit")))
    return out


def for_check(kind: str, admin: bool, only: set | None = None) -> list[Engine]:
    """The engines that run for this kind of check, for a visitor or for the owner.
    `only` limits it to some engines (e.g. a tester link made for Sightengine + Pangram)."""
    return [e for e in all_engines()
            if kind in e.kinds and (e.public or admin) and (only is None or e.key in only)]


def available_kinds(admin: bool, only: set | None = None) -> dict[str, bool]:
    """{'image': True, 'audio': False, ...} - which tabs work for this person right now."""
    engines = [e for e in all_engines() if only is None or e.key in only]
    return {k: any(k in e.kinds and (e.public or admin) for e in engines) for k in KINDS}
