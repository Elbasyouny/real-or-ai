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

from . import db, meta_check, texts, worker
from .config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

BASE = Path(__file__).parent
templates = Jinja2Templates(directory=BASE / "templates")

IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp",
               "image/gif": ".gif", "image/avif": ".avif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".3gp", ".mkv", ".avi"}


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
    """Return ('image'|'video'|None, file extension)."""
    ctype = (upload.content_type or "").lower()
    ext = Path(upload.filename or "").suffix.lower()
    if ctype in IMAGE_TYPES:
        return "image", IMAGE_TYPES[ctype]
    if ctype.startswith("video/") or ext in VIDEO_EXT:
        return "video", ext if ext in VIDEO_EXT else ".mp4"
    if ext in (".jpg", ".jpeg", ".png", ".webp"):
        return "image", ext
    return None, ext


# ---------- public pages ----------

# Date of the current Terms of Use / Privacy Policy. Changing it makes every
# visitor accept again (their "accepted" cookie no longer matches).
LEGAL_UPDATED = "2026-11-27"


def has_accepted(request: Request) -> bool:
    return request.cookies.get("accepted") == LEGAL_UPDATED


def cost_of(kind: str) -> int:
    """Detector operations one check uses: 10 per image (2 models x 5)."""
    return 10 * (settings().video_frames if kind == "video" else 1)


def budget(kind: str | None = None) -> dict:
    """How much of the detector plan is used/left today and this month."""
    s = settings()
    today = db.kuwait_day()
    used_day, used_month = db.ops_used(today), db.ops_used(today[:7])
    left = max(0, min(s.plan_ops_per_day - used_day, s.plan_ops_per_month - used_month))
    return {"used_day": used_day, "used_month": used_month, "left": left,
            "photos_left": left // cost_of("image"), "videos_left": left // cost_of("video"),
            "per_day": s.plan_ops_per_day, "per_month": s.plan_ops_per_month}


def budget_allows(kind: str) -> bool:
    if settings().detector == "fake":
        return True
    return budget()["left"] >= cost_of(kind)


def free_left(uid: str) -> int:
    """Free checks this visitor has left (they get FREE_CHECKS in total)."""
    return max(0, settings().free_checks - db.user_checks_total(uid))


def is_admin(request: Request) -> bool:
    """The logged-in owner has no per-person limit (the plan budget still applies)."""
    cookie = request.cookies.get(ADMIN_COOKIE, "")
    return bool(settings().admin_password and cookie
                and secrets.compare_digest(cookie, admin_session_value()))


def quota_ctx(request: Request, uid: str) -> dict:
    admin_user = is_admin(request)
    return {"left": free_left(uid), "free_total": settings().free_checks, "is_admin": admin_user}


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
                file: UploadFile | None = File(None), lang: str = Form("en")):
    lang = lang if lang in ("ar", "en") else "en"
    uid, new = get_uid(request)
    s = settings()
    if not has_accepted(request):  # enforced on the server, not just in the page
        return RedirectResponse(f"/?lang={lang}", status_code=303)

    def error(key: str, **kw):
        return render(request, "index.html", lang, uid, new, status_code=400,
                      error=texts.ui(key, lang, **kw), recent=db.user_recent(uid),
                      **quota_ctx(request, uid))

    if not file or not file.filename:
        return error("need_file")
    kind, ext = media_kind(file)
    db.touch_user(uid, lang)
    if kind is None:
        db.add_request(uid, "unsupported", "unsupported")
        return error("unsupported")
    if not is_admin(request) and free_left(uid) <= 0:
        db.add_request(uid, kind, "limited")
        return RedirectResponse(f"/pricing?lang={lang}", status_code=303)
    # Animated GIF/WebP are checked on several frames, so budget them like a video
    cost_kind = "video" if ext in (".gif", ".webp") else kind
    if db.checks_today() >= s.daily_check_limit or not budget_allows(cost_kind):
        db.add_request(uid, kind, "limited")
        return error("limit")

    # Save the upload to disk, stopping if it is too big
    token = secrets.token_urlsafe(16)
    path = s.media_dir / f"{token}{ext}"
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
    background.add_task(worker.process, request_id, path, kind)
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
    ctx = {"row": row, "processing": row["status"] == "processing",
           "what": texts.MESSAGES[f"what_{row['kind']}"][lang] if row["kind"] in ("image", "video") else "",
           "result_url": f"{public_base(request)}/r/{token}"}
    if row["verdict"]:
        # The meter shows the strongest AI signal we found (Content Credentials saying
        # "AI" count as 100). It is a detector score, not a probability.
        meta = json.loads(row["meta"]) if row["meta"] else {}
        if row["reason"] in ("ai_c2pa", "ai_metadata"):
            ctx["meter"] = 100
        elif row["ai_score"] is not None:
            ctx["meter"] = round(max(row["ai_score"], row["deepfake_score"] or 0) * 100)
        ctx["details"] = [
            (texts.ui("d_ai", lang), f"{row['ai_score']:.2f}" if row["ai_score"] is not None else "–"),
            (texts.ui("d_df", lang), f"{row['deepfake_score']:.2f}" if row["deepfake_score"] is not None else "–"),
            (texts.ui("d_frames", lang), str(len(json.loads(row["frame_scores"]))) if row["frame_scores"] else "1"),
            (texts.ui("d_c2pa", lang),
             texts.ui("c2pa_yes", lang, by=texts.MESSAGES["by"][lang].format(name=row["c2pa_by"]) if row["c2pa_by"] else "")
             if row["c2pa_found"] else texts.ui("c2pa_none", lang)),
            (texts.ui("d_meta_ai", lang), meta.get("ai_marker") or texts.ui("none_found", lang)),
            (texts.ui("d_camera", lang), meta.get("camera") or texts.ui("none_found", lang)),
            (texts.ui("d_software", lang), meta.get("software") or texts.ui("none_found", lang)),
        ]
        # Supporting evidence from the file's hidden details (never decides on its own)
        evidence = []
        if meta.get("camera"):
            evidence.append(texts.ui("ev_camera", lang, camera=meta["camera"]))
        if meta.get("software"):
            evidence.append(texts.ui("ev_software", lang, software=meta["software"]))
        if evidence and row["reason"] != "ai_metadata":
            ctx["evidence"] = evidence
        ctx["verdict_text"] = texts.headline(row["verdict"], row["kind"], lang)
        if row["confidence"]:
            ctx["confidence_text"] = texts.CONFIDENCE[row["confidence"]][lang]
        ctx["reason_text"] = texts.reason_text(row["reason"], lang, row["c2pa_by"], meta.get("ai_marker"))
        if row["c2pa_found"] and row["reason"] != "ai_c2pa":
            ctx["c2pa_text"] = texts.c2pa_text(lang, row["c2pa_by"])
        # Reverse image search links (only while the file still exists)
        if has_media:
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
    if row["admin_verdict"] or row["admin_note"]:
        ctx["admin_verdict_text"] = texts.VERDICTS.get(row["admin_verdict"] or "", {}).get(lang, "")
    ctx["has_media"] = has_media
    return render(request, "result.html", lang, **ctx)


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
    review = db.get_review(row["id"]) if row else None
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


@app.get("/admin", response_class=HTMLResponse, dependencies=[Depends(admin)])
def admin_home(request: Request):
    return render(request, "admin.html", "en", rows=db.recent_requests(100),
                  today=db.checks_today(), limit=settings().daily_check_limit,
                  usage=budget(), per_user_rows=db.per_user_today(), interest=db.interest_summary(),
                  meta_text=lambda m: meta_check.short_text(json.loads(m)),
                  free_checks=settings().free_checks,
                  csrf=csrf_token(), verdicts=texts.VERDICTS)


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
