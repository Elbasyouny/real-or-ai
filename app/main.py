"""
The web server.

Public pages
  GET  /              upload page
  POST /check         receive an upload, start the check, go to the result page
  GET  /r/<token>     private result page (refreshes itself while checking)
  GET  /privacy       privacy notice
  GET  /setup         one-time setup page (only when ALLOW_SETUP=1 and no admin password yet)

Admin pages (password protected, user name "admin")
  GET  /admin             every check, with the media, scores and a review form
  POST /admin/review/<id> save your own verdict (shown on the user's result page)
  GET  /admin/stats       daily usage and repeat users
  GET  /admin/export.csv  the full log as a spreadsheet file
"""
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from fastapi.templating import Jinja2Templates

from . import db, engines, meta_check, testset, texts, worker
from .config import settings
from .engines import budget, cost_of

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

BASE = Path(__file__).parent
templates = Jinja2Templates(directory=BASE / "templates")

IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
               "image/gif": ".gif", "image/avif": ".avif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".3gp", ".mkv", ".avi"}
AUDIO_TYPES = {"audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/mp4": ".m4a", "audio/x-m4a": ".m4a",
               "audio/m4a": ".m4a", "audio/aac": ".aac", "audio/ogg": ".ogg", "audio/opus": ".opus",
               "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav", "audio/webm": ".weba",
               "audio/flac": ".flac", "audio/amr": ".amr", "audio/3gpp": ".3gp"}
AUDIO_EXT = {".mp3", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".wav", ".weba", ".flac", ".amr"}


# ---------- start-up: create tables, start the hourly clean-up ----------

def _cleanup_loop() -> None:
    while True:
        try:
            n = worker.purge_expired()
            if n:
                log.info("Deleted %s expired media files", n)
        except Exception:
            log.exception("Clean-up failed")
        time.sleep(600)  # every 10 minutes


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init()
    settings().media_dir.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_cleanup_loop, daemon=True).start()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


# ---------- helpers ----------

def get_lang(request: Request) -> str:
    """?lang=ar|en wins, then the saved cookie, then the phone's language."""
    q = request.query_params.get("lang")
    if q in ("ar", "en"):
        return q
    c = request.cookies.get("lang")
    if c in ("ar", "en"):
        return c
    return "ar" if "ar" in request.headers.get("accept-language", "")[:5].lower() else "en"


def get_uid(request: Request) -> tuple[str, bool]:
    """Anonymous visitor id kept in a cookie. Returns (uid, is_new_cookie)."""
    uid = request.cookies.get("uid", "")
    if len(uid) == 32 and uid.isalnum():
        return uid, False
    return secrets.token_hex(16), True


def render(request: Request, name: str, lang: str, uid: str | None = None,
           new_uid: bool = False, status_code: int = 200, **ctx) -> HTMLResponse:
    s = settings()
    resp = templates.TemplateResponse(
        request, name,
        {"lang": lang, "dir": "rtl" if lang == "ar" else "ltr",
         "t": lambda key, **kw: texts.ui(key, lang, **kw),
         "vlabel": lambda key: texts.VERDICTS[key][lang],
         "support": s.support_contact, "max_mb": s.max_media_mb,
         "save_tips": texts.SAVE_TIPS, "screen_rec": texts.SCREEN_RECORDING, **ctx},
        status_code=status_code,
    )
    resp.set_cookie("lang", lang, max_age=3600 * 24 * 365, samesite="lax")
    if uid and new_uid:
        resp.set_cookie("uid", uid, max_age=3600 * 24 * 730, httponly=True, samesite="lax")
    return resp


def media_kind(upload: UploadFile) -> tuple[str | None, str]:
    """Return ('image'|'video'|'audio'|None, file extension)."""
    ctype = (upload.content_type or "").lower().split(";")[0].strip()
    ext = Path(upload.filename or "").suffix.lower()
    if ctype in IMAGE_TYPES:
        return "image", IMAGE_TYPES[ctype]
    if ctype.startswith("audio/") or (ext in AUDIO_EXT and not ctype.startswith("video/")):
        return "audio", ext if ext in AUDIO_EXT else AUDIO_TYPES.get(ctype, ".m4a")
    if ctype.startswith("video/") or ext in VIDEO_EXT:
        return "video", ext if ext in VIDEO_EXT else ".mp4"
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        return "image", ext
    return None, ext


# ---------- public pages ----------

# Date of the current Terms of Use / Privacy Policy. Changing it makes every
# visitor accept again (their "accepted" cookie no longer matches).
LEGAL_UPDATED = "2026-12-04"


def has_accepted(request: Request) -> bool:
    return request.cookies.get("accepted") == LEGAL_UPDATED


def free_left(uid: str) -> int:
    """Free checks this visitor has left today (FREE_CHECKS per day, renewed at midnight Kuwait time)."""
    return max(0, settings().free_checks - db.user_free_used_today(uid))


def is_admin(request: Request) -> bool:
    """The logged-in owner has no per-person limit (the plan budget still applies)."""
    cookie = request.cookies.get(ADMIN_COOKIE, "")
    return bool(settings().admin_password and cookie
                and secrets.compare_digest(cookie, admin_session_value()))


TESTER_COOKIE = "tester"


def current_tester(request: Request) -> dict | None:
    """A valid private tester link opened in this browser (every engine, for a short time)."""
    return db.active_tester(request.cookies.get(TESTER_COOKIE, ""), get_uid(request)[0])


def kuwait_time(iso: str) -> str:
    from datetime import datetime
    return datetime.fromisoformat(iso).astimezone(db.KUWAIT).strftime("%Y-%m-%d %H:%M")


def tester_scope(tester: dict | None) -> set | None:
    """The engines a tester link is limited to (None = every engine)."""
    return set(tester["engines"].split(",")) if tester and tester.get("engines") else None


def quota_ctx(request: Request, uid: str) -> dict:
    admin_user = is_admin(request)
    tester = None if admin_user else current_tester(request)
    full = admin_user or tester is not None
    scope = tester_scope(tester)
    s = settings()
    ctx = {"left": tester["left"] if tester else free_left(uid), "free_total": s.free_checks,
           "is_admin": admin_user, "avail": engines.available_kinds(full, scope), "text_min": s.text_min_chars,
           "text_max": s.text_max_chars, "audio_sec": s.audio_seconds}
    if tester:
        extra = sorted({e.vendor for e in engines.all_engines()
                        if not e.public and (scope is None or e.key in scope)})
        ctx["tester"] = {"left": tester["left"], "until": kuwait_time(tester["expires_at"]),
                         "vendors": ", ".join(extra)}
    return ctx


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    lang = get_lang(request)
    uid, new = get_uid(request)
    if not has_accepted(request):
        return render(request, "accept.html", lang, uid, new)
    return render(request, "index.html", lang, uid, new, recent=db.user_recent(uid),
                  **quota_ctx(request, uid))


@app.post("/accept")
def accept(request: Request, lang: str = Form("en"), agree: str = Form("")):
    """Record that this visitor accepted the current Terms and Privacy Policy."""
    lang = lang if lang in ("ar", "en") else "en"
    uid, new = get_uid(request)
    if not agree:
        return render(request, "accept.html", lang, uid, new, status_code=400,
                      error=texts.ui("need_consent", lang))
    db.touch_user(uid, lang)
    db.record_acceptance(uid, LEGAL_UPDATED)
    resp = RedirectResponse(f"/?lang={lang}", status_code=303)
    resp.set_cookie("accepted", LEGAL_UPDATED, max_age=3600 * 24 * 730, httponly=True, samesite="lax")
    if new:
        resp.set_cookie("uid", uid, max_age=3600 * 24 * 730, httponly=True, samesite="lax")
    return resp


@app.post("/check")
async def check(request: Request, background: BackgroundTasks,
                file: UploadFile | None = File(None), text: str = Form(""),
                lang: str = Form("en")):
    lang = lang if lang in ("ar", "en") else "en"
    uid, new = get_uid(request)
    s = settings()
    if not has_accepted(request):  # enforced on the server, not just in the page
        return RedirectResponse(f"/?lang={lang}", status_code=303)

    def error(key: str, tab: str = "media", text_value: str = "", **kw):
        return render(request, "index.html", lang, uid, new, status_code=400,
                      error=texts.ui(key, lang, **kw), recent=db.user_recent(uid),
                      tab=tab, text_value=text_value, **quota_ctx(request, uid))

    text = text.strip()
    if (not file or not file.filename) and not text:
        return error("need_file")
    if file and file.filename:
        kind, ext = media_kind(file)
    else:
        kind, ext = "text", ".txt"
    db.touch_user(uid, lang)
    if kind is None:
        db.add_request(uid, "unsupported", "unsupported")
        return error("unsupported")
    if kind == "text":
        if len(text) < s.text_min_chars:
            return error("text_too_short", tab="text", text_value=text, n=s.text_min_chars,
                         w=s.text_min_chars // 5)
        if len(text) > s.text_max_chars:
            return error("text_too_long", tab="text", text_value=text[:s.text_max_chars], n=s.text_max_chars)
    admin_user = is_admin(request)
    tester = None if admin_user else current_tester(request)
    full = admin_user or tester is not None  # the owner and invited testers get every engine
    scope = tester_scope(tester)              # ...unless the tester link names only some
    if not engines.for_check(kind, full, scope):  # e.g. voice before a voice engine is connected
        db.add_request(uid, kind, "unavailable")
        return error("kind_unavailable", tab={"audio": "audio", "text": "text"}.get(kind, "media"))
    if not full and free_left(uid) <= 0:
        db.add_request(uid, kind, "limited")
        return RedirectResponse(f"/pricing?lang={lang}", status_code=303)
    # Animated GIF/WebP are checked on several frames, so budget them like a video
    cost_kind = "video" if ext in (".gif", ".webp") else kind
    if db.checks_today() >= s.daily_check_limit or not any(
            e.allows(cost_kind) for e in engines.for_check(kind, full, scope)):
        db.add_request(uid, kind, "limited")
        return error("limit")

    # Save the upload (or the pasted text) to disk, stopping if it is too big
    token = secrets.token_urlsafe(16)
    path = s.media_dir / f"{token}{ext}"
    if kind == "text":
        path.write_text(text, encoding="utf-8")
    else:
        max_bytes = s.max_media_mb * 1024 * 1024
        size = 0
        with path.open("wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > max_bytes:
                    break
                out.write(chunk)
        if size > max_bytes:
            path.unlink(missing_ok=True)
            db.add_request(uid, kind, "too_big")
            return error("too_big", mb=s.max_media_mb)

    request_id = db.add_request(uid, kind, "processing", token=token)
    if tester:
        db.update_request(request_id, tester_id=tester["id"])
    screenshot_name = kind == "image" and any(
        w in (file.filename or "").lower() for w in ("screenshot", "screen shot", "screen_shot", "لقطة شاشة"))
    background.add_task(worker.process, request_id, path, kind, None, full, screenshot=screenshot_name,
                        only=scope)
    resp = RedirectResponse(f"/r/{token}", status_code=303)
    if new:
        resp.set_cookie("uid", uid, max_age=3600 * 24 * 730, httponly=True, samesite="lax")
    return resp


@app.get("/r/{token}", response_class=HTMLResponse)
def result(request: Request, token: str):
    lang = get_lang(request)
    row = db.get_by_token(token)
    if not row:
        return render(request, "index.html", lang, status_code=404,
                      error=texts.ui("not_found", lang), recent=[])
    review = db.get_review(row["id"])
    has_media = bool(review and review["media_path"] and Path(review["media_path"]).exists())
    visual = row["kind"] in ("image", "video")
    has_media = has_media and visual  # the thumbnail and search buttons are for photos/videos
    file_exists = bool(review and review["media_path"] and Path(review["media_path"]).exists())
    ctx = {"row": row, "processing": row["status"] == "processing",
           "what": texts.MESSAGES[f"what_{row['kind']}"][lang] if f"what_{row['kind']}" in texts.MESSAGES else "",
           "result_url": f"{public_base(request)}/r/{token}"}
    if row["kind"] == "text" and file_exists:
        excerpt = Path(review["media_path"]).read_text(encoding="utf-8", errors="replace")
        ctx["excerpt"] = excerpt[:400] + ("…" if len(excerpt) > 400 else "")
    if row["verdict"]:
        # The meter shows the strongest AI signal we found (Content Credentials saying
        # "AI" count as 100). It is a detector score, not a probability.
        meta = json.loads(row["meta"]) if row["meta"] else {}
        if row["reason"] in ("ai_c2pa", "ai_metadata"):
            ctx["meter"] = 100
        elif row["ai_score"] is not None:
            ctx["meter"] = round(max(row["ai_score"], row["deepfake_score"] or 0) * 100)
        none = texts.ui("none_found", lang)
        details = [(texts.ui("d_ai", lang), f"{row['ai_score']:.2f}" if row["ai_score"] is not None else "–")]
        if visual:
            details += [
                (texts.ui("d_df", lang), f"{row['deepfake_score']:.2f}" if row["deepfake_score"] is not None else "–"),
                (texts.ui("d_frames", lang), str(len(json.loads(row["frame_scores"]))) if row["frame_scores"] else "1"),
            ]
        if row["kind"] != "text":
            details += [
                (texts.ui("d_c2pa", lang),
                 texts.ui("c2pa_yes", lang, by=texts.MESSAGES["by"][lang].format(name=row["c2pa_by"]) if row["c2pa_by"] else "")
                 if row["c2pa_found"] else texts.ui("c2pa_none", lang)),
                (texts.ui("d_meta_ai", lang), meta.get("ai_marker") or none),
                (texts.ui("d_software", lang), meta.get("software") or none),
            ]
            if visual:
                details.insert(-1, (texts.ui("d_camera", lang), meta.get("camera") or none))
        ctx["details"] = details
        ctx.update(engine_panel(row, lang))
        # Supporting evidence from the file's hidden details (never decides on its own)
        evidence = []
        if meta.get("camera"):
            evidence.append(texts.ui("ev_camera", lang, camera=meta["camera"]))
        if meta.get("software"):
            evidence.append(texts.ui("ev_software", lang, software=meta["software"]))
        for e in ctx.get("engines", []):
            if e.get("ai_voice") is not None and e["ai_voice"] >= settings().ai_threshold:
                evidence.append(texts.ui("ev_ai_voice", lang, pct=round(e["ai_voice"] * 100)))
                break
        if meta.get("screenshot") and row["reason"] != "screenshot":
            evidence.append(texts.ui("ev_screenshot", lang))
        if evidence and row["reason"] != "ai_metadata":
            ctx["evidence"] = evidence
        ctx["verdict_text"] = texts.headline(row["verdict"], row["kind"], lang)
        if row["reason"] == "partly_ai_text":
            ctx["verdict_text"] = texts.ui("h_partly_ai", lang)
        if row["kind"] == "text" and meta.get("chars", 10 ** 6) < 500:
            ctx["short_text"] = True
        if row["confidence"]:
            ctx["confidence_text"] = texts.CONFIDENCE[row["confidence"]][lang]
        ctx["reason_text"] = texts.reason_text(row["reason"], lang, row["c2pa_by"], meta.get("ai_marker"))
        if row["c2pa_found"] and row["reason"] != "ai_c2pa":
            ctx["c2pa_text"] = texts.c2pa_text(lang, row["c2pa_by"])
        # Reverse image search links (photos and videos, only while the file still exists)
        if not visual:
            ctx["can_delete"] = file_exists
        elif has_media:
            image_url = quote(f"{public_base(request)}/r/{token}/search.jpg", safe="")
            ctx["search_links"] = [
                ("Google Lens", f"https://lens.google.com/uploadbyurl?url={image_url}"),
                ("Bing", f"https://www.bing.com/images/search?view=detailv2&iss=sbi&q=imgurl:{image_url}"),
            ]
            ctx["search_help"] = texts.ui("search_help", lang,
                                          what=texts.ui(f"search_what_{row['kind']}", lang))
            ctx["can_delete"] = True
        else:
            ctx["search_gone"] = True
        ctx["just_deleted"] = request.query_params.get("deleted") == "1"
    if row["verdict"]:
        uid = request.cookies.get("uid", "")
        ctx["can_feedback"] = bool(uid) and uid == row["user_id"]
        fb = db.get_feedback(row["id"])
        if fb and ctx["can_feedback"]:
            ctx["feedback"] = fb
            ctx["feedback_result"] = feedback_outcome(fb["truth"], row["verdict"])
    if row["reason"] == "screenshot":
        ctx["verdict_text"] = texts.ui("h_screenshot", lang)
    if row["admin_verdict"] or row["admin_note"]:
        ctx["admin_verdict_text"] = texts.VERDICTS.get(row["admin_verdict"] or "", {}).get(lang, "")
    ctx["has_media"] = has_media
    return render(request, "result.html", lang, **ctx)


def engine_panel(row, lang: str) -> dict:
    """What each engine said, for the result page ("Engine 1: 92% AI signal")."""
    items = []
    for e in db.engine_results_for([row["id"]]).get(row["id"], []):
        item = {"number": e["number"], "status": e["status"], "label": e["label"]}
        if e["status"] == "ok" and e["ai_score"] is not None:
            item["pct"] = round(max(e["ai_score"], e["deepfake_score"] or 0) * 100)
            item["label_text"] = texts.ui(f"eng_{e['label']}", lang)
            extra = json.loads(e["extra"]) if e["extra"] else {}
            item["ai_voice"] = extra.get("ai_voice")
        else:
            item["status_text"] = texts.ui("eng_busy" if e["status"] == "busy" else "eng_error", lang)
        items.append(item)
    if not items:
        return {}
    labels = [i["label"] for i in items if "pct" in i]
    summary = texts.ui("engines_summary", lang, n=len(labels), ai=labels.count("ai"),
                       real=labels.count("real"), unsure=labels.count("unclear"))
    return {"engines": items, "engines_summary": summary}


@app.get("/t/{token}")
def open_tester_link(request: Request, token: str):
    """A private tester link: remember it in this browser, then show the normal site."""
    tester = db.active_tester(token)
    lang = get_lang(request)
    if not tester:
        return render(request, "index.html", lang, status_code=410, error=texts.ui("tester_expired", lang),
                      recent=[], **quota_ctx(request, get_uid(request)[0]))
    resp = RedirectResponse(f"/?lang={lang}", status_code=303)
    resp.set_cookie(TESTER_COOKIE, token, max_age=3600 * 24 * 14, httponly=True, samesite="lax")
    return resp


def feedback_outcome(truth: str, verdict: str | None) -> str:
    """right / wrong / unsure (we said Unclear) / unknown (they don't know either)."""
    if truth == "unknown" or not verdict:
        return "unknown"
    if verdict == "unclear":
        return "unsure"
    said_ai = verdict == "ai"
    return "right" if said_ai == (truth in ("ai", "partly_ai")) else "wrong"


@app.post("/r/{token}/feedback")
def give_feedback(request: Request, token: str, truth: str = Form(""), comment: str = Form(""),
                  keep: str = Form(""), lang: str = Form("en")):
    """'Did we get it right?' Only the person who made the check can answer (and allow keeping the file)."""
    lang = lang if lang in ("ar", "en") else "en"
    row = db.get_by_token(token)
    uid = request.cookies.get("uid", "")
    if not row or not uid or uid != row["user_id"]:
        raise HTTPException(404, "Not found")
    if truth not in ("ai", "partly_ai", "real", "unknown"):
        return RedirectResponse(f"/r/{token}?lang={lang}#feedback", status_code=303)
    keep_file = bool(keep) and truth != "unknown"
    db.add_feedback(row["id"], uid, truth, comment.strip()[:500], keep_file)
    if keep_file:
        meta = json.loads(row["meta"]) if row["meta"] else {}
        category = "from users" + (" · screenshot" if meta.get("screenshot") else "")
        try:
            testset.add_from_request(row["id"], truth, category, comment.strip()[:200])
        except ValueError:
            pass  # the file was already deleted: the answer is still counted
    return RedirectResponse(f"/r/{token}?lang={lang}#feedback", status_code=303)


@app.get("/api/status/{token}")
def status(token: str):
    """Polled by the result page every second or so while a check is running."""
    row = db.get_by_token(token)
    if not row:
        raise HTTPException(404, "Not found")
    return {"status": row["status"], "stage": row["stage"] or "credentials"}


def public_base(request: Request) -> str:
    """This site's public address, as the visitor sees it (works behind Cloudflare/Render)."""
    s = settings()
    if s.public_base_url and "localhost" not in s.public_base_url:
        return s.public_base_url
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return f"{proto}://{request.headers.get('host', request.url.netloc)}"


@app.get("/r/{token}/search.jpg")
def search_image(token: str):
    """
    The image Google Lens / Bing download when the user taps a search button.
    Only reachable with the private result token, and only until the file is deleted.
    """
    row = db.get_by_token(token)
    review = db.get_review(row["id"]) if row and row["kind"] in ("image", "video") else None
    if not review or not review["media_path"] or not Path(review["media_path"]).exists():
        raise HTTPException(404, "Not available")
    path = worker.make_search_image(Path(review["media_path"]), row["kind"])
    return FileResponse(path, media_type="image/jpeg",
                        headers={"Cache-Control": "no-store", "X-Robots-Tag": "noindex"})


@app.post("/r/{token}/delete")
def delete_my_file(token: str, lang: str = Form("en")):
    """The user deletes their file (and search still) right now. The anonymous log stays."""
    row = db.get_by_token(token)
    if not row:
        raise HTTPException(404, "Not found")
    worker.delete_media(row["id"])
    return RedirectResponse(f"/r/{token}?lang={lang if lang in ('ar', 'en') else 'en'}&deleted=1",
                            status_code=303)


# ---------- "Get more checks" (measures who would pay; nobody is charged yet) ----------

@app.get("/pricing", response_class=HTMLResponse)
def pricing(request: Request):
    lang = get_lang(request)
    uid, new = get_uid(request)
    s = settings()
    return render(request, "pricing.html", lang, uid, new, s=s,
                  thanks=request.query_params.get("thanks") == "1", **quota_ctx(request, uid))


@app.post("/pricing/interest")
def pricing_interest(request: Request, plan: str = Form(""), price_feel: str = Form(""),
                     email: str = Form(""), lang: str = Form("en")):
    lang = lang if lang in ("ar", "en") else "en"
    uid, new = get_uid(request)
    if plan not in ("pack", "monthly"):
        raise HTTPException(400, "Unknown plan")
    email = email.strip()[:200]
    if email and ("@" not in email or " " in email):
        email = ""  # ignore anything that isn't an email address
    db.add_interest(uid, plan, price_feel if price_feel in ("too_high", "fair", "cheap") else None,
                    email or None)
    resp = RedirectResponse(f"/pricing?lang={lang}&thanks=1", status_code=303)
    if new:
        resp.set_cookie("uid", uid, max_age=3600 * 24 * 730, httponly=True, samesite="lax")
    return resp


@app.get("/privacy", response_class=HTMLResponse)
def privacy(request: Request):
    s = settings()
    return render(request, "privacy.html", get_lang(request), operator=s.operator_name,
                  updated=LEGAL_UPDATED, review_hours=s.review_hours)


@app.get("/terms", response_class=HTMLResponse)
def terms(request: Request):
    return render(request, "terms.html", get_lang(request), operator=settings().operator_name,
                  updated=LEGAL_UPDATED)


@app.get("/health", response_class=PlainTextResponse)
def health():
    return "ok"


# ---------- one-time setup (lets you enter keys from your phone) ----------

def setup_allowed() -> bool:
    return os.environ.get("ALLOW_SETUP") == "1" and not settings().admin_password


def save_env(values: dict[str, str]) -> None:
    """Write settings into the local .env file (never into code) and apply them now."""
    env_file = Path(os.environ.get("ENV_FILE", ".env"))
    lines = env_file.read_text(encoding="utf-8").splitlines() if env_file.exists() else []
    keep = [ln for ln in lines if ln.split("=", 1)[0].strip() not in values]
    keep += [f"{k}={v}" for k, v in values.items()]
    env_file.write_text("\n".join(keep) + "\n", encoding="utf-8")
    os.environ.update(values)
    settings.cache_clear()


@app.get("/setup", response_class=HTMLResponse)
def setup_page(request: Request):
    if not setup_allowed():
        return RedirectResponse("/admin", status_code=303)
    return render(request, "setup.html", "en")


@app.post("/setup", response_class=HTMLResponse)
def setup_save(request: Request, admin_password: str = Form(""),
               sightengine_api_user: str = Form(""), sightengine_api_secret: str = Form(""),
               support_contact: str = Form("")):
    if not setup_allowed():
        return RedirectResponse("/admin", status_code=303)
    error = None
    if len(admin_password) < 8:
        error = "The admin password must be at least 8 characters."
    elif not sightengine_api_user.strip() or not sightengine_api_secret.strip():
        error = "Please paste both the Sightengine API user and API secret."
    if error:
        return render(request, "setup.html", "en", error=error, status_code=400)
    values = {
        "SIGHTENGINE_API_USER": sightengine_api_user.strip(),
        "SIGHTENGINE_API_SECRET": sightengine_api_secret.strip(),
        "DETECTOR": "sightengine",
        "ADMIN_PASSWORD": admin_password,
    }
    if support_contact.strip():
        values["SUPPORT_CONTACT"] = support_contact.strip()
    save_env(values)
    log.info("Setup completed from the web page")
    return RedirectResponse("/admin", status_code=303)


# ---------- admin ----------

security = HTTPBasic(auto_error=False)
ADMIN_COOKIE = "admin_session"
_failed_logins: list[float] = []  # times of recent wrong passwords (anti-guessing)


class NeedLogin(Exception):
    def __init__(self, next_path: str):
        self.next_path = next_path


@app.exception_handler(NeedLogin)
def _to_login(request: Request, exc: NeedLogin):
    return RedirectResponse(f"/admin/login?next={quote(exc.next_path, safe='/')}", status_code=303)


def admin_session_value() -> str:
    """Cookie value proving the admin logged in. Changes if the password changes."""
    key = settings().admin_password.encode()
    return hmac.new(key, b"admin-session-v1", hashlib.sha256).hexdigest()


def password_ok(given: str) -> bool:
    pw = settings().admin_password
    return bool(pw) and secrets.compare_digest(given.encode(), pw.encode())


def admin(request: Request, creds: HTTPBasicCredentials | None = Depends(security)) -> None:
    """Allow the admin in with the login cookie (or, for tools, the old user/password header)."""
    if settings().admin_password:
        cookie = request.cookies.get(ADMIN_COOKIE, "")
        if cookie and secrets.compare_digest(cookie, admin_session_value()):
            return
        if creds and creds.username == "admin" and password_ok(creds.password):
            return
    raise NeedLogin(request.url.path)


def too_many_failures() -> bool:
    now = time.time()
    _failed_logins[:] = [t for t in _failed_logins if now - t < 600]
    return len(_failed_logins) >= 10  # 10 wrong passwords in 10 minutes -> wait


@app.get("/admin/login", response_class=HTMLResponse)
def admin_login_page(request: Request, next: str = "/admin"):
    return render(request, "login.html", "en", next=next if next.startswith("/admin") else "/admin")


@app.post("/admin/login")
def admin_login(request: Request, password: str = Form(""), next: str = Form("/admin")):
    target = next if next.startswith("/admin") and not next.startswith("/admin/login") else "/admin"
    if too_many_failures():
        return render(request, "login.html", "en", next=target, status_code=429,
                      error="Too many wrong attempts. Wait 10 minutes and try again.")
    if not password_ok(password):
        _failed_logins.append(time.time())
        time.sleep(1)  # slows down guessing
        return render(request, "login.html", "en", next=target, status_code=401,
                      error="Wrong password.")
    resp = RedirectResponse(target, status_code=303)
    https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
    resp.set_cookie(ADMIN_COOKIE, admin_session_value(), max_age=3600 * 24 * 30,
                    httponly=True, samesite="lax", secure=https)
    return resp


@app.get("/admin/logout")
def admin_logout():
    resp = RedirectResponse("/admin/login", status_code=303)
    resp.delete_cookie(ADMIN_COOKIE)
    return resp


def csrf_token() -> str:
    """Hidden form value that stops other websites from submitting admin forms."""
    key = (settings().admin_password + "|csrf").encode()
    return hmac.new(key, b"admin-forms", hashlib.sha256).hexdigest()[:32]


def feedback_summary() -> dict:
    """How often the site, and each engine, matched what people said it really was."""
    from collections import Counter
    site, per_engine, comments = Counter(), {}, []
    fbs = db.all_feedback()
    results = db.engine_results_for([f["request_id"] for f in fbs])
    for f in fbs:
        site[feedback_outcome(f["truth"], f["verdict"])] += 1
        if f["comment"]:
            comments.append(f)
        if f["truth"] == "unknown":
            continue
        for e in results.get(f["request_id"], []):
            if e["status"] == "ok" and e["label"]:
                name = f"Engine {e['number']} · {VENDORS.get(e['engine'], e['engine'])}"
                per_engine.setdefault(name, Counter())[feedback_outcome(f["truth"], e["label"] if e["label"] != "unclear" else "unclear")] += 1
    return {"total": len(fbs), "site": site, "engines": dict(sorted(per_engine.items())), "comments": comments[:20]}


VENDORS = {"sightengine": "Sightengine", "aiornot": "AI or Not", "pangram": "Pangram",
           "vosco": "Vosco", "sapling": "Sapling", "fake": "Test engine"}
KIND_NAMES = {"image": "📷 Photos", "video": "🎥 Videos", "audio": "🎙️ Voice", "text": "📝 Text"}


@app.get("/admin", response_class=HTMLResponse, dependencies=[Depends(admin)])
def admin_home(request: Request):
    rows = db.recent_requests(100)
    excerpts = {}
    for r in rows:
        if r["kind"] == "text" and r["media_path"] and Path(r["media_path"]).exists():
            excerpts[r["id"]] = Path(r["media_path"]).read_text(encoding="utf-8", errors="replace")[:1500]
    return render(request, "admin.html", "en", rows=rows,
                  today=db.checks_today(), limit=settings().daily_check_limit,
                  usage=budget(), per_user_rows=db.per_user_today(), interest=db.interest_summary(),
                  meta_text=lambda m: meta_check.short_text(json.loads(m)),
                  free_checks=settings().free_checks, excerpts=excerpts,
                  engine_rows=db.engine_results_for([r["id"] for r in rows]), vendors=VENDORS,
                  engines_on=engines.all_engines(), testers=db.list_testers(),
                  in_testset={r["id"]: db.test_item_for_request(r["id"]) for r in rows},
                  feedback={r["id"]: db.get_feedback(r["id"]) for r in rows},
                  fb_summary=feedback_summary(), feedback_outcome=feedback_outcome,
                  truths=testset.TRUTHS, categories=testset.CATEGORIES,
                  base=public_base(request), kuwait_time=kuwait_time,
                  csrf=csrf_token(), verdicts=texts.VERDICTS)


@app.get("/admin/testset", response_class=HTMLResponse, dependencies=[Depends(admin)])
def admin_testset(request: Request):
    items = db.test_items()
    latest = db.test_results_latest()
    for it in items:
        res = latest.get(it["id"], {})
        it["answers"] = sorted(res.values(), key=lambda r: r["number"] or 99)
        it["site"] = testset.site_verdict(it, res)
        it["site_outcome"] = testset.outcome(it["truth"], it["site"])
        if it["kind"] == "text" and Path(it["path"]).exists():
            it["excerpt"] = Path(it["path"]).read_text(encoding="utf-8", errors="replace")[:220]
    pairs = testset.missing()
    return render(request, "testset.html", "en", items=items, board=testset.scoreboard(),
                  est=testset.estimate(pairs), progress=testset.progress, csrf=csrf_token(),
                  truths=testset.TRUTHS, categories=testset.CATEGORIES, vendors=VENDORS,
                  outcome=testset.outcome, kind_names=KIND_NAMES, msg=request.query_params.get("msg"))


@app.post("/admin/testset/add", dependencies=[Depends(admin)])
async def admin_testset_add(file: UploadFile | None = File(None), text: str = Form(""),
                            truth: str = Form(""), category: str = Form(""), note: str = Form(""),
                            permission: str = Form(""), csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    if truth not in testset.TRUTHS:
        raise HTTPException(400, "Pick the true answer")
    if not permission:
        return RedirectResponse("/admin/testset?msg=permission", status_code=303)
    if file and file.filename:
        kind, ext = media_kind(file)
        if kind is None:
            return RedirectResponse("/admin/testset?msg=type", status_code=303)
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"upload{ext}"
            src.write_bytes(await file.read())
            testset.add_file(src, kind, truth, category.strip()[:60], note.strip()[:200])
    elif text.strip():
        testset.add_text(text, truth, category.strip()[:60], note.strip()[:200])
    else:
        return RedirectResponse("/admin/testset?msg=empty", status_code=303)
    return RedirectResponse("/admin/testset?msg=added", status_code=303)


@app.post("/admin/testset/from/{request_id}", dependencies=[Depends(admin)])
def admin_testset_from_check(request_id: int, truth: str = Form(""), category: str = Form(""),
                             permission: str = Form(""), csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    if truth not in testset.TRUTHS or not permission:
        return RedirectResponse(f"/admin?msg=testset#r{request_id}", status_code=303)
    try:
        testset.add_from_request(request_id, truth, category.strip()[:60])
    except ValueError:
        return RedirectResponse(f"/admin?msg=gone#r{request_id}", status_code=303)
    return RedirectResponse(f"/admin#r{request_id}", status_code=303)


@app.post("/admin/testset/run", dependencies=[Depends(admin)])
def admin_testset_run(background: BackgroundTasks, csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    background.add_task(testset.run_missing)
    return RedirectResponse("/admin/testset?msg=running", status_code=303)


@app.post("/admin/testset/{item_id}/delete", dependencies=[Depends(admin)])
def admin_testset_delete(item_id: int, csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    item = db.test_item(item_id)
    if item:
        Path(item["path"]).unlink(missing_ok=True)
        db.delete_test_item(item_id)
    return RedirectResponse("/admin/testset", status_code=303)


@app.get("/admin/testset/{item_id}/file", dependencies=[Depends(admin)])
def admin_testset_file(item_id: int):
    item = db.test_item(item_id)
    if not item or not Path(item["path"]).exists():
        raise HTTPException(404, "Not found")
    return FileResponse(item["path"], headers={"Cache-Control": "no-store"})


@app.post("/admin/testers", dependencies=[Depends(admin)])
def admin_add_tester(name: str = Form(""), hours: int = Form(24), checks: int = Form(10),
                     per_person: str = Form(""), engines_on: list[str] = Form([]), csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    known = {e.key for e in engines.all_engines()}
    chosen = [k for k in engines_on if k in known]
    db.add_tester(name.strip()[:60], max(1, min(hours, 24 * 14)), max(1, min(checks, 500)),
                  chosen if chosen and len(chosen) < len(known) else None,
                  max(0, min(int(per_person) if per_person.strip().isdigit() else 0, 100)) or None)
    return RedirectResponse("/admin#testers", status_code=303)


@app.post("/admin/testers/{tester_id}/revoke", dependencies=[Depends(admin)])
def admin_revoke_tester(tester_id: int, csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    db.revoke_tester(tester_id)
    return RedirectResponse("/admin#testers", status_code=303)


@app.get("/admin/engines", response_class=HTMLResponse, dependencies=[Depends(admin)])
def admin_engines(request: Request):
    s = settings()
    keyed = []
    for prefix, vendor, number, supports, _make, how, note in engines.KEYED:
        keyed.append({"prefix": prefix, "vendor": vendor, "number": number, "supports": supports,
                      "supports_text": ", ".join(KIND_NAMES[k].split(" ", 1)[1].lower() for k in supports),
                      "has_key": bool(getattr(s, f"{prefix}_api_key")), "kinds": getattr(s, f"{prefix}_kinds"),
                      "public": getattr(s, f"{prefix}_public"), "limit": getattr(s, f"{prefix}_daily_limit"),
                      "today": db.engine_checks_today(prefix), "how": how, "note": note,
                      "needs": engines.PUBLIC_NEEDS.get(prefix, "the company's permission")})
    per_kind = {k: {"owner": len(engines.for_check(k, True)), "public": len(engines.for_check(k, False))}
                for k in engines.KINDS}
    return render(request, "admin_engines.html", "en", s=s, csrf=csrf_token(), usage=budget(),
                  keyed=keyed, per_kind=per_kind, kind_names=KIND_NAMES,
                  saved=request.query_params.get("saved"))


@app.post("/admin/engines", dependencies=[Depends(admin)])
async def admin_engines_save(request: Request):
    """Save engine keys and switches into .env (never into code). Takes effect at once."""
    form = await request.form()
    if not secrets.compare_digest(str(form.get("csrf", "")), csrf_token()):
        raise HTTPException(403, "Bad form token")
    values = {"SIGHTENGINE_PUBLIC": "1" if form.get("sightengine_public") else "0"}
    for prefix, _vendor, _number, supports, _make, _how, _note in engines.KEYED:
        env = prefix.upper()
        values[f"{env}_PUBLIC"] = "1" if form.get(f"{prefix}_public") else "0"
        values[f"{env}_KINDS"] = ",".join(k for k in supports if form.get(f"{prefix}_{k}"))
        key = str(form.get(f"{prefix}_api_key", "")).strip()
        if key:  # empty = keep the saved key
            values[f"{env}_API_KEY"] = key
        if form.get(f"{prefix}_remove"):
            values[f"{env}_API_KEY"] = ""
        try:
            values[f"{env}_DAILY_LIMIT"] = str(max(0, int(str(form.get(f"{prefix}_daily_limit", "")))))
        except ValueError:
            pass
    save_env(values)
    log.info("Engine settings saved from the admin page")
    return RedirectResponse("/admin/engines?saved=1", status_code=303)


@app.get("/admin/media/{request_id}", dependencies=[Depends(admin)])
def admin_media(request_id: int):
    review = db.get_review(request_id)
    if not review or not review["media_path"] or not Path(review["media_path"]).exists():
        raise HTTPException(404, "Media already deleted")
    return FileResponse(review["media_path"], headers={"Cache-Control": "no-store"})


@app.post("/admin/review/{request_id}", dependencies=[Depends(admin)])
def admin_review(request_id: int, verdict: str = Form(""), note: str = Form(""),
                 csrf: str = Form("")):
    if not secrets.compare_digest(csrf, csrf_token()):
        raise HTTPException(403, "Bad form token")
    if verdict not in ("", "ai", "real", "unclear"):
        raise HTTPException(400, "Bad verdict")
    db.update_request(request_id, admin_verdict=verdict or None, admin_note=note.strip()[:1000] or None,
                      admin_sent_at=db.now_utc().isoformat())
    return RedirectResponse(f"/admin#r{request_id}", status_code=303)


@app.get("/admin/stats", response_class=HTMLResponse, dependencies=[Depends(admin)])
def admin_stats(request: Request):
    return render(request, "stats.html", "en", days=db.daily_stats(30), totals=db.totals())


@app.get("/admin/export.csv", dependencies=[Depends(admin)])
def admin_export():
    rows = db.all_requests()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(rows[0].keys() if rows else ["id"])
    for r in rows:
        w.writerow(list(r))
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=checks.csv"})
