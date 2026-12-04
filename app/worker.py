"""
Runs ONE check from start to finish, in the background:
  1. read Content Credentials (C2PA) and the file's hidden details (photos, videos, voice)
  2. ask every detection engine that runs for this check ("Engine 1", "Engine 2"...)
  3. combine their answers into one verdict and save everything in the log
  4. keep the file for manual review (deleted later by `purge_expired`),
     or delete it right away if REVIEW_HOURS is 0
"""
import json
import logging
import statistics
import tempfile
from pathlib import Path

from . import c2pa_check, db, meta_check
from .config import settings
from .detector import QUOTA_CODES, trim_borders
from .engines import for_check as engines_for
from .verdict import decide_multi, engine_label

log = logging.getLogger(__name__)


def _is_quota(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    return code in QUOTA_CODES or code == "quota"


def run_engines(request_id: int, path: Path, kind: str, admin: bool, trim: bool = False,
                only: set | None = None) -> list[dict]:
    """Ask each engine in turn. One engine failing never stops the others."""
    if trim:  # photos: send a copy without screenshot bars (the original is kept for review)
        with tempfile.TemporaryDirectory() as tmp:
            return _run_engines(request_id, trim_borders(path, Path(tmp)), kind, admin, path, only)
    return _run_engines(request_id, path, kind, admin, path, only)


def _run_engines(request_id: int, path: Path, kind: str, admin: bool, original: Path,
                 only: set | None = None) -> list[dict]:
    engines = engines_for(kind, admin, only)
    cost_kind = "video" if original.suffix.lower() in (".gif", ".webp") else kind
    results = []
    for i, eng in enumerate(engines, 1):
        stage = f"engine:{i}:{len(engines)}"
        db.update_request(request_id, stage=stage)
        res = {"engine": eng.key, "number": eng.number, "status": "ok",
               "ai": None, "deepfake": None, "label": None, "extra": None, "error": None}
        if not eng.allows(cost_kind):
            res["status"] = "busy"  # this engine's daily budget is used up
        else:
            try:
                out = eng.check(path, kind, progress=lambda j, m, st=stage: db.update_request(
                    request_id, stage=f"{st}:frame:{j}:{m}"))
                res["ai"] = float(out["ai"])
                res["deepfake"] = None if out.get("deepfake") is None else float(out["deepfake"])
                res["label"] = engine_label(res["ai"], res["deepfake"])
                res["extra"] = {k: v for k, v in out.items() if k not in ("ai", "deepfake")} or None
            except Exception as exc:
                res["status"] = "busy" if _is_quota(exc) else "error"
                res["error"] = str(exc)[:300]
                log.warning("Engine %s failed for request %s: %s", eng.key, request_id, res["error"])
        db.add_engine_result(request_id, kind, res)
        results.append(res)
    return results


def process(request_id: int, path: Path, kind: str, phone: str | None = None,
            admin: bool = False, screenshot: bool = False, only: set | None = None) -> None:
    # `stage` lets the result page show live progress while we work
    db.update_request(request_id, stage="credentials")
    if kind == "text":
        c2 = {"found": False}
        meta = {"chars": len(path.read_text(encoding="utf-8").strip())}
    else:
        c2 = c2pa_check.read_credentials(path)
        meta = meta_check.read_metadata(path, kind)  # our own free check (no API)
        if screenshot and kind == "image":  # e.g. "Screenshot_20261127-205524.png"
            meta["screenshot"] = True

    # Only trim when there are no Content Credentials (cropping would drop them)
    results = run_engines(request_id, path, kind, admin, trim=kind == "image" and not c2.get("found"),
                          only=only)
    ok = [r for r in results if r["ai"] is not None]

    db.update_request(request_id, stage="deciding")
    verdict, reason, confidence = decide_multi(c2, results, meta, kind)
    dfs = [r["deepfake"] for r in ok if r["deepfake"] is not None]
    frames = next((r["extra"].get("frame_scores") for r in ok if r["extra"] and r["extra"].get("frame_scores")), None)
    errors = "; ".join(f"{r['engine']}: {r['error']}" for r in results if r["error"])
    db.update_request(
        request_id,
        status="done" if (ok or reason in ("ai_c2pa", "ai_metadata")) else "failed",
        meta=json.dumps(meta) if meta else None,
        verdict=verdict,
        reason=reason,
        confidence=confidence,
        frame_scores=json.dumps(frames) if frames else None,
        # the combined scores: the average over the engines that answered
        ai_score=statistics.mean(r["ai"] for r in ok) if ok else None,
        deepfake_score=statistics.mean(dfs) if dfs else None,
        c2pa=c2pa_check.short_text(c2) if kind != "text" else "n/a",
        c2pa_found=int(bool(c2.get("found"))),
        c2pa_by=c2pa_check.display_name(c2) if c2.get("found") else None,
        error=errors or None,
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
