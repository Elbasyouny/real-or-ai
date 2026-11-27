"""
Runs ONE check from start to finish, in the background:
  1. read Content Credentials (C2PA)
  2. run the AI / deepfake detector
  3. decide the verdict and save it in the log
  4. keep the file for manual review (deleted later by `purge_expired`),
     or delete it right away if REVIEW_HOURS is 0
"""
import json
import logging
from pathlib import Path

from . import c2pa_check, db, meta_check
from .config import settings
from .detector import QUOTA_CODES, get_detector
from .verdict import decide

log = logging.getLogger(__name__)


def process(request_id: int, path: Path, kind: str, phone: str | None = None) -> None:
    # `stage` lets the result page show live progress while we work
    db.update_request(request_id, stage="credentials")
    c2 = c2pa_check.read_credentials(path)
    meta = meta_check.read_metadata(path, kind)  # our own free check (no API)
    scores, error, quota = None, None, False
    db.update_request(request_id, stage="detecting")
    try:
        scores = get_detector().check(
            path, kind,
            progress=lambda i, n: db.update_request(request_id, stage=f"frame:{i}:{n}"))
    except Exception as exc:
        error = str(exc)[:300]
        quota = getattr(exc, "code", None) in QUOTA_CODES
        log.warning("Detector failed for request %s: %s", request_id, error)

    db.update_request(request_id, stage="deciding")
    verdict, reason, confidence = decide(c2, scores, meta)
    if quota and reason == "failed":
        reason = "busy"  # tell the user to come back tomorrow, not "we couldn't analyse"
    db.update_request(
        request_id,
        status="done" if (scores or reason in ("ai_c2pa", "ai_metadata")) else "failed",
        meta=json.dumps(meta),
        verdict=verdict,
        reason=reason,
        confidence=confidence,
        frame_scores=json.dumps(scores.get("frame_scores")) if scores and scores.get("frame_scores") else None,
        ai_score=scores["ai"] if scores else None,
        deepfake_score=scores["deepfake"] if scores else None,
        c2pa=c2pa_check.short_text(c2),
        c2pa_found=int(bool(c2.get("found"))),
        c2pa_by=c2pa_check.display_name(c2),
        error=error,
        stage="done",
    )
    if settings().review_hours > 0:
        db.add_review(request_id, phone, str(path), kind)
    else:
        path.unlink(missing_ok=True)


def search_image_path(media: Path) -> Path:
    """Where we keep the still image used for 'Search for the original'."""
    return media.with_name(media.stem + "_search.jpg")


def make_search_image(media: Path, kind: str) -> Path:
    """
    A JPEG to hand to Google Lens / Bing: a copy of the photo, or the middle
    frame of the video. Made on first use, deleted with the media.
    """
    out = search_image_path(media)
    if out.exists():
        return out
    from PIL import Image
    if kind == "video":
        from .detector import extract_frames
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            frame = extract_frames(media, Path(tmp), 1)[0]
            with Image.open(frame) as im:
                im.convert("RGB").save(out, "JPEG", quality=90)
    else:
        with Image.open(media) as im:
            im = im.convert("RGB")
            im.thumbnail((2000, 2000))
            im.save(out, "JPEG", quality=90)
    return out


def delete_media(request_id: int) -> None:
    """Delete one check's media file, its search still, and the review row now."""
    review = db.get_review(request_id)
    if review and review["media_path"]:
        p = Path(review["media_path"])
        p.unlink(missing_ok=True)
        search_image_path(p).unlink(missing_ok=True)
    db.delete_review(request_id)


def purge_expired() -> int:
    """Delete media (and phone numbers) whose review time is over. Returns count."""
    rows = db.pop_expired_reviews()
    for r in rows:
        if r["media_path"]:
            p = Path(r["media_path"])
            p.unlink(missing_ok=True)
            search_image_path(p).unlink(missing_ok=True)
    # Safety net: remove any stray file older than the review window
    import time
    limit = time.time() - max(settings().review_hours, 1) * 3600
    media_dir = settings().media_dir
    if media_dir.exists():
        for f in media_dir.iterdir():
            if f.is_file() and f.stat().st_mtime < limit:
                f.unlink(missing_ok=True)
    return len(rows)
