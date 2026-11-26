"""
Runs ONE check from start to finish, in the background:
  1. read Content Credentials (C2PA)
  2. run the AI / deepfake detector
  3. decide the verdict and save it in the log
  4. keep the file for manual review (deleted later by `purge_expired`),
     or delete it right away if REVIEW_HOURS is 0
"""
import logging
from pathlib import Path

from . import c2pa_check, db
from .config import settings
from .detector import get_detector
from .verdict import decide

log = logging.getLogger(__name__)


def process(request_id: int, path: Path, kind: str, phone: str | None = None) -> None:
    c2 = c2pa_check.read_credentials(path)
    scores, error = None, None
    try:
        scores = get_detector().check(path, kind)
    except Exception as exc:
        error = str(exc)[:300]
        log.warning("Detector failed for request %s: %s", request_id, error)

    verdict, reason = decide(c2, scores)
    db.update_request(
        request_id,
        status="done" if (scores or reason == "ai_c2pa") else "failed",
        verdict=verdict,
        reason=reason,
        ai_score=scores["ai"] if scores else None,
        deepfake_score=scores["deepfake"] if scores else None,
        c2pa=c2pa_check.short_text(c2),
        c2pa_found=int(bool(c2.get("found"))),
        c2pa_by=c2pa_check.display_name(c2),
        error=error,
    )
    if settings().review_hours > 0:
        db.add_review(request_id, phone, str(path), kind)
    else:
        path.unlink(missing_ok=True)


def purge_expired() -> int:
    """Delete media (and phone numbers) whose review time is over. Returns count."""
    rows = db.pop_expired_reviews()
    for r in rows:
        if r["media_path"]:
            Path(r["media_path"]).unlink(missing_ok=True)
    # Safety net: remove any stray file older than the review window
    import time
    limit = time.time() - max(settings().review_hours, 1) * 3600
    media_dir = settings().media_dir
    if media_dir.exists():
        for f in media_dir.iterdir():
            if f.is_file() and f.stat().st_mtime < limit:
                f.unlink(missing_ok=True)
    return len(rows)
