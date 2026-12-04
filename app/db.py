"""
The log database (a single SQLite file - no database server needed).

Three tables:
  users     - one row per person, keyed by an ANONYMOUS id (never the phone number)
  requests  - one row per message that asked for something (the demand log)
  reviews   - temporary rows that let you review a check and reply to the user.
              They hold the phone number and the media file path, and are
              DELETED (with the media file) after REVIEW_HOURS.
"""
import hashlib
import json
import hmac
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from .config import settings

KUWAIT = timezone(timedelta(hours=3))  # Kuwait is UTC+3 all year (no daylight saving)

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id     TEXT PRIMARY KEY,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,      -- last message FROM the user (WhatsApp 24h window)
    lang        TEXT,               -- 'ar', 'en' or NULL (unknown -> reply in both)
    opted_out   INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS requests (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id         TEXT UNIQUE,     -- provider message id (stops double-processing)
    token          TEXT UNIQUE,     -- random id used in the private result link /r/<token>
    channel        TEXT NOT NULL DEFAULT 'web',  -- web / whatsapp
    user_id        TEXT NOT NULL,
    created_at     TEXT NOT NULL,   -- UTC time
    day            TEXT NOT NULL,   -- date in Kuwait time, for daily stats
    kind           TEXT NOT NULL,   -- image / video / link / unsupported
    status         TEXT NOT NULL,   -- processing / done / failed / limited / too_big
    is_repeat      INTEGER NOT NULL DEFAULT 0,  -- had this user checked something before?
    verdict        TEXT,            -- ai / real / unclear
    reason         TEXT,
    ai_score       REAL,
    deepfake_score REAL,
    c2pa           TEXT,            -- short summary of Content Credentials
    c2pa_found     INTEGER NOT NULL DEFAULT 0,
    c2pa_by        TEXT,            -- who signed the credentials, e.g. OpenAI
    error          TEXT,
    admin_verdict  TEXT,
    admin_note     TEXT,
    admin_sent_at  TEXT
);
CREATE TABLE IF NOT EXISTS reviews (
    request_id  INTEGER PRIMARY KEY,
    phone       TEXT,               -- only for WhatsApp (web users have no phone number)
    media_path  TEXT,
    media_type  TEXT,
    expires_at  TEXT NOT NULL
);
-- people who said they'd pay (the "Get more checks" page). Nobody is charged.
CREATE TABLE IF NOT EXISTS interest (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    day         TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    plan        TEXT NOT NULL,       -- pack / monthly
    price_feel  TEXT,                -- too_high / fair / cheap (optional)
    email       TEXT                 -- optional, only to tell them when paid plans launch
);
-- every detector API call and the "operations" it cost (the plan's unit of usage)
CREATE TABLE IF NOT EXISTS api_usage (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    day         TEXT NOT NULL,       -- Kuwait date
    operations  INTEGER NOT NULL,
    note        TEXT
);
-- what each detection engine said about each check ("Engine 1", "Engine 2", ...)
CREATE TABLE IF NOT EXISTS engine_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id  INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    day         TEXT NOT NULL,       -- Kuwait date
    engine      TEXT NOT NULL,       -- e.g. sightengine, aiornot (never shown to visitors)
    number      INTEGER NOT NULL,    -- the public name: "Engine <number>"
    kind        TEXT,
    status      TEXT NOT NULL,       -- ok / error / busy (daily limit or plan quota)
    ai_score    REAL,                -- 0..1, chance it's AI-made (as this engine sees it)
    deepfake_score REAL,             -- 0..1 face-swap score, if the engine gives one
    label       TEXT,                -- ai / real / unclear, by our thresholds
    extra       TEXT,                -- JSON: frames, the engine's own verdict, ...
    error       TEXT
);
CREATE INDEX IF NOT EXISTS idx_engine_results_req ON engine_results(request_id);
-- what people say a check really was ("did we get it right?")
CREATE TABLE IF NOT EXISTS feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id  INTEGER NOT NULL,
    created_at  TEXT NOT NULL,
    user_id     TEXT,
    truth       TEXT NOT NULL,        -- ai / partly_ai / real / unknown
    comment     TEXT,
    keep_file   INTEGER NOT NULL DEFAULT 0
);
-- the test set: files/texts whose true answer we know, to measure each engine
CREATE TABLE IF NOT EXISTS testset (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    kind         TEXT NOT NULL,        -- image / video / audio / text
    truth        TEXT NOT NULL,        -- ai / partly_ai / real
    category     TEXT,
    note         TEXT,
    path         TEXT NOT NULL,        -- copy kept in DATA_DIR/testset (not auto-deleted)
    info         TEXT,                 -- JSON: Content Credentials + metadata, read when added
    from_request INTEGER               -- the check it came from, if any
);
CREATE TABLE IF NOT EXISTS testset_results (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id        INTEGER NOT NULL,
    engine         TEXT NOT NULL,
    number         INTEGER,
    run_at         TEXT NOT NULL,
    status         TEXT NOT NULL,      -- ok / error / busy
    ai_score       REAL,
    deepfake_score REAL,
    label          TEXT,               -- ai / real / unclear
    extra          TEXT,
    error          TEXT,
    source         TEXT                -- run / imported (copied from a past check)
);
-- private tester links: the owner invites someone to try every engine for a short time
CREATE TABLE IF NOT EXISTS testers (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    token       TEXT NOT NULL UNIQUE,
    name        TEXT,
    created_at  TEXT NOT NULL,
    expires_at  TEXT NOT NULL,
    max_checks  INTEGER NOT NULL,
    revoked     INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_requests_day ON requests(day);
CREATE INDEX IF NOT EXISTS idx_requests_user ON requests(user_id);
"""

CHECK_KINDS = ("image", "video")


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def kuwait_day(dt: datetime | None = None) -> str:
    return (dt or now_utc()).astimezone(KUWAIT).strftime("%Y-%m-%d")


@contextmanager
def connect():
    s = settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(s.db_path, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


# Columns added after the first version. init() adds them to an existing database.
NEW_COLUMNS = {
    "requests": {"confidence": "TEXT", "frame_scores": "TEXT", "stage": "TEXT",
                 "meta": "TEXT", "tester_id": "INTEGER"},
    "users": {"accepted_at": "TEXT", "accepted_version": "TEXT"},
    "testers": {"engines": "TEXT",    # comma list of engine keys; empty = every engine
                "per_person": "INTEGER"},  # a group link: max checks for each person (browser)
}


def init() -> None:
    with connect() as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.executescript(SCHEMA)
        for table, cols in NEW_COLUMNS.items():
            have = {row["name"] for row in c.execute(f"PRAGMA table_info({table})")}
            for name, sql_type in cols.items():
                if name not in have:
                    c.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")


def anonymous_id(phone: str) -> str:
    """Turn a phone number into a stable anonymous id (can't be reversed)."""
    digits = "".join(ch for ch in phone if ch.isdigit())
    key = settings().user_id_secret.encode()
    return hmac.new(key, digits.encode(), hashlib.sha256).hexdigest()[:16]


# ---------- users ----------

def touch_user(user_id: str, lang: str | None) -> tuple[sqlite3.Row, bool]:
    """Record that a user messaged us. Returns (user_row, is_new_user)."""
    ts = now_utc().isoformat()
    with connect() as c:
        row = c.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
        is_new = row is None
        if is_new:
            c.execute(
                "INSERT INTO users(user_id, first_seen, last_seen, lang) VALUES (?,?,?,?)",
                (user_id, ts, ts, lang),
            )
        else:
            # Only overwrite the language when this message actually told us one
            c.execute(
                "UPDATE users SET last_seen=?, lang=COALESCE(?, lang) WHERE user_id=?",
                (ts, lang, user_id),
            )
        row = c.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
    return row, is_new


def record_acceptance(user_id: str, version: str) -> None:
    """Keep proof that this (anonymous) visitor accepted the Terms/Privacy version."""
    with connect() as c:
        c.execute("UPDATE users SET accepted_at=?, accepted_version=? WHERE user_id=?",
                  (now_utc().isoformat(), version, user_id))


def set_opt_out(user_id: str, value: bool) -> None:
    with connect() as c:
        c.execute("UPDATE users SET opted_out=? WHERE user_id=?", (int(value), user_id))


def get_user(user_id: str):
    with connect() as c:
        return c.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()


# ---------- requests ----------

def message_seen(msg_id: str) -> bool:
    with connect() as c:
        return c.execute("SELECT 1 FROM requests WHERE msg_id=?", (msg_id,)).fetchone() is not None


def checks_today() -> int:
    with connect() as c:
        return c.execute(
            "SELECT COUNT(*) FROM requests WHERE day=? AND kind IN ('image','video','audio','text') "
            "AND status NOT IN ('limited','unavailable')",
            (kuwait_day(),),
        ).fetchone()[0]


def user_checks_total(user_id: str) -> int:
    """Checks that used up a free check (refused or failed attempts don't count)."""
    with connect() as c:
        return c.execute(
            "SELECT COUNT(*) FROM requests WHERE user_id=? AND kind IN ('image','video','audio','text') "
            "AND status IN ('processing','done')", (user_id,)).fetchone()[0]


def add_interest(user_id: str, plan: str, price_feel: str | None, email: str | None) -> None:
    now = now_utc()
    with connect() as c:
        c.execute("INSERT INTO interest(created_at, day, user_id, plan, price_feel, email) "
                  "VALUES (?,?,?,?,?,?)",
                  (now.isoformat(), kuwait_day(now), user_id, plan, price_feel, email))


def interest_summary():
    with connect() as c:
        rows = c.execute("SELECT * FROM interest ORDER BY id DESC").fetchall()
        people = c.execute("SELECT COUNT(DISTINCT user_id) FROM interest").fetchone()[0]
        out_of_free = c.execute(
            "SELECT COUNT(*) FROM (SELECT user_id FROM requests WHERE kind IN ('image','video','audio','text') "
            "AND status IN ('processing','done') GROUP BY user_id HAVING COUNT(*) >= ?)",
            (settings().free_checks,)).fetchone()[0]
    return {"rows": rows, "people": people, "out_of_free": out_of_free,
            "pack": sum(r["plan"] == "pack" for r in rows),
            "monthly": sum(r["plan"] == "monthly" for r in rows),
            "emails": sum(bool(r["email"]) for r in rows)}


def user_checks_today(user_id: str) -> int:
    with connect() as c:
        return c.execute(
            "SELECT COUNT(*) FROM requests WHERE day=? AND user_id=? AND kind IN ('image','video','audio','text') "
            "AND status NOT IN ('limited','unavailable')",
            (kuwait_day(), user_id),
        ).fetchone()[0]


def add_request(user_id: str, kind: str, status: str, msg_id: str | None = None,
                token: str | None = None, channel: str = "web") -> int:
    now = now_utc()
    with connect() as c:
        prior = c.execute(
            "SELECT COUNT(*) FROM requests WHERE user_id=? AND kind IN ('image','video','audio','text')",
            (user_id,),
        ).fetchone()[0]
        cur = c.execute(
            "INSERT INTO requests(msg_id, token, channel, user_id, created_at, day, kind, status, "
            "is_repeat) VALUES (?,?,?,?,?,?,?,?,?)",
            (msg_id, token, channel, user_id, now.isoformat(), kuwait_day(now), kind, status,
             int(prior > 0)),
        )
        return cur.lastrowid


def get_by_token(token: str):
    with connect() as c:
        return c.execute("SELECT * FROM requests WHERE token=?", (token,)).fetchone()


def user_recent(user_id: str, limit: int = 10):
    with connect() as c:
        return c.execute(
            "SELECT * FROM requests WHERE user_id=? AND token IS NOT NULL "
            "ORDER BY id DESC LIMIT ?", (user_id, limit),
        ).fetchall()


def update_request(request_id: int, **fields) -> None:
    if not fields:
        return
    cols = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE requests SET {cols} WHERE id=?", (*fields.values(), request_id))


def get_request(request_id: int):
    with connect() as c:
        return c.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()


def recent_requests(limit: int = 100):
    with connect() as c:
        return c.execute(
            "SELECT r.*, v.media_path, v.media_type, v.expires_at, u.last_seen, u.lang "
            "FROM requests r LEFT JOIN reviews v ON v.request_id = r.id "
            "LEFT JOIN users u ON u.user_id = r.user_id "
            "ORDER BY r.id DESC LIMIT ?",
            (limit,),
        ).fetchall()


def all_requests():
    with connect() as c:
        return c.execute(
            "SELECT id, channel, user_id, created_at, day, kind, status, is_repeat, verdict, "
            "reason, ai_score, deepfake_score, c2pa, admin_verdict FROM requests ORDER BY id"
        ).fetchall()


# ---------- reviews (temporary, hold phone + media) ----------

def add_review(request_id: int, phone: str | None, media_path: str | None, media_type: str) -> None:
    expires = now_utc() + timedelta(hours=settings().review_hours)
    with connect() as c:
        c.execute(
            "INSERT OR REPLACE INTO reviews(request_id, phone, media_path, media_type, expires_at) "
            "VALUES (?,?,?,?,?)",
            (request_id, phone, media_path, media_type, expires.isoformat()),
        )


def get_review(request_id: int):
    with connect() as c:
        return c.execute("SELECT * FROM reviews WHERE request_id=?", (request_id,)).fetchone()


def delete_review(request_id: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM reviews WHERE request_id=?", (request_id,))


def pop_expired_reviews() -> list[sqlite3.Row]:
    """Remove expired review rows and return them (so their files can be deleted)."""
    now = now_utc().isoformat()
    with connect() as c:
        rows = c.execute("SELECT * FROM reviews WHERE expires_at <= ?", (now,)).fetchall()
        c.execute("DELETE FROM reviews WHERE expires_at <= ?", (now,))
    return rows


# ---------- detector usage (plan budget) ----------

def add_api_usage(operations: int, note: str | None = None) -> None:
    now = now_utc()
    with connect() as c:
        c.execute("INSERT INTO api_usage(created_at, day, operations, note) VALUES (?,?,?,?)",
                  (now.isoformat(), kuwait_day(now), int(operations), note))


def ops_used(day_prefix: str) -> int:
    """Operations used on a day ('2026-11-27') or in a month ('2026-11')."""
    with connect() as c:
        return c.execute("SELECT COALESCE(SUM(operations),0) FROM api_usage WHERE day LIKE ?",
                         (day_prefix + "%",)).fetchone()[0]


def per_user_today():
    with connect() as c:
        return c.execute(
            "SELECT substr(user_id,1,8) AS user, COUNT(*) AS checks FROM requests "
            "WHERE day=? AND kind IN ('image','video','audio','text') AND status NOT IN ('limited','unavailable') "
            "GROUP BY user_id ORDER BY checks DESC", (kuwait_day(),)).fetchall()


# ---------- stats for the admin page ----------

def daily_stats(days: int = 30):
    """Per day: checks, unique users, new users, returning users, verdict counts."""
    with connect() as c:
        return c.execute(
            """
            SELECT r.day,
                   SUM(r.status != 'limited')                 AS checks,
                   COUNT(DISTINCT r.user_id)                  AS users,
                   -- is_repeat = 0 means this was the user's very first check
                   COUNT(DISTINCT CASE WHEN r.is_repeat = 0 THEN r.user_id END) AS new_users,
                   COUNT(DISTINCT CASE WHEN r.is_repeat = 1 THEN r.user_id END) AS returning_users,
                   SUM(r.verdict = 'ai')      AS ai,
                   SUM(r.verdict = 'real')    AS real,
                   SUM(r.verdict = 'unclear') AS unclear,
                   SUM(r.kind = 'video')      AS videos,
                   SUM(r.status = 'limited')  AS refused_limit
            FROM requests r
            WHERE r.kind IN ('image','video','audio','text')
            GROUP BY r.day ORDER BY r.day DESC LIMIT ?
            """,
            (days,),
        ).fetchall()


def totals():
    with connect() as c:
        q = lambda sql: c.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "users": q("SELECT COUNT(*) FROM users"),
            "users_with_checks": q(
                "SELECT COUNT(DISTINCT user_id) FROM requests WHERE kind IN ('image','video','audio','text')"),
            "checks": q("SELECT COUNT(*) FROM requests WHERE kind IN ('image','video','audio','text')"),
            "links": q("SELECT COUNT(*) FROM requests WHERE kind='link'"),
            # came back = sent 2+ checks
            "repeat_users": q(
                "SELECT COUNT(*) FROM (SELECT user_id FROM requests WHERE kind IN ('image','video','audio','text') "
                "GROUP BY user_id HAVING COUNT(*) >= 2)"),
            # came back on a different day = the stronger demand signal
            "repeat_users_other_day": q(
                "SELECT COUNT(*) FROM (SELECT user_id FROM requests WHERE kind IN ('image','video','audio','text') "
                "GROUP BY user_id HAVING COUNT(DISTINCT day) >= 2)"),
            "admin_followups": q("SELECT COUNT(*) FROM requests WHERE admin_sent_at IS NOT NULL"),
        }


# ---------- free checks per day, and per-engine results ----------

def user_free_used_today(user_id: str) -> int:
    """Today's checks that used one of this visitor's free checks (failed ones don't count)."""
    with connect() as c:
        return c.execute(
            "SELECT COUNT(*) FROM requests WHERE day=? AND user_id=? "
            "AND kind IN ('image','video','audio','text') AND status IN ('processing','done')",
            (kuwait_day(), user_id)).fetchone()[0]


def add_engine_result(request_id: int, kind: str, res: dict) -> None:
    now = now_utc()
    with connect() as c:
        c.execute(
            "INSERT INTO engine_results(request_id, created_at, day, engine, number, kind, status, "
            "ai_score, deepfake_score, label, extra, error) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (request_id, now.isoformat(), kuwait_day(now), res["engine"], res["number"], kind,
             res["status"], res.get("ai"), res.get("deepfake"), res.get("label"),
             json.dumps(res.get("extra")) if res.get("extra") else None, res.get("error")))


def engine_checks_today(engine: str) -> int:
    """API calls an engine was asked to make today (used for its daily cap)."""
    with connect() as c:
        return c.execute("SELECT COUNT(*) FROM engine_results WHERE engine=? AND day=? "
                         "AND status != 'busy'", (engine, kuwait_day())).fetchone()[0]


def engine_results_for(request_ids: list[int]) -> dict[int, list]:
    """{request_id: [engine result rows, Engine 1 first]}"""
    if not request_ids:
        return {}
    marks = ",".join("?" * len(request_ids))
    out: dict[int, list] = {}
    with connect() as c:
        for row in c.execute(f"SELECT * FROM engine_results WHERE request_id IN ({marks}) "
                             "ORDER BY number, id", list(request_ids)):
            out.setdefault(row["request_id"], []).append(row)
    return out


# ---------- tester links ----------

def add_tester(name: str, hours: int, max_checks: int, engines: list[str] | None = None,
               per_person: int | None = None) -> str:
    import secrets
    token = secrets.token_urlsafe(16)
    now = now_utc()
    with connect() as c:
        c.execute("INSERT INTO testers(token, name, created_at, expires_at, max_checks, engines, per_person) "
                  "VALUES (?,?,?,?,?,?,?)",
                  (token, name or None, now.isoformat(), (now + timedelta(hours=hours)).isoformat(), max_checks,
                   ",".join(engines) if engines else None, per_person or None))
    return token


def tester_checks_used(tester_id: int) -> int:
    with connect() as c:
        return c.execute("SELECT COUNT(*) FROM requests WHERE tester_id=? AND status IN ('processing','done')",
                         (tester_id,)).fetchone()[0]


def active_tester(token: str, user_id: str | None = None) -> dict | None:
    """The tester link if it is still valid (not expired, not revoked, checks left), else None.
    For a group link, also this person's own checks left."""
    if not token:
        return None
    with connect() as c:
        row = c.execute("SELECT * FROM testers WHERE token=?", (token,)).fetchone()
        if not row or row["revoked"] or datetime.fromisoformat(row["expires_at"]) <= now_utc():
            return None
        left = row["max_checks"] - tester_checks_used(row["id"])
        if row["per_person"] and user_id:
            mine = c.execute("SELECT COUNT(*) FROM requests WHERE tester_id=? AND user_id=? "
                             "AND status IN ('processing','done')", (row["id"], user_id)).fetchone()[0]
            left = min(left, row["per_person"] - mine)
    return {**dict(row), "left": left} if left > 0 else None


def list_testers() -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM testers ORDER BY id DESC LIMIT 20").fetchall()
    now = now_utc()
    out = []
    for r in rows:
        used = tester_checks_used(r["id"])
        live = not r["revoked"] and datetime.fromisoformat(r["expires_at"]) > now and used < r["max_checks"]
        out.append({**dict(r), "used": used, "live": live})
    return out


def revoke_tester(tester_id: int) -> None:
    with connect() as c:
        c.execute("UPDATE testers SET revoked=1 WHERE id=?", (tester_id,))


# ---------- test set ----------

def add_test_item(kind: str, truth: str, category: str, note: str, path: str, info: str,
                  from_request: int | None) -> int:
    with connect() as c:
        cur = c.execute("INSERT INTO testset(created_at, kind, truth, category, note, path, info, from_request) "
                        "VALUES (?,?,?,?,?,?,?,?)",
                        (now_utc().isoformat(), kind, truth, category or None, note or None, path, info, from_request))
        return cur.lastrowid


def update_test_item(item_id: int, **fields) -> None:
    cols = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE testset SET {cols} WHERE id=?", (*fields.values(), item_id))


def test_items() -> list:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM testset ORDER BY id DESC")]


def test_item(item_id: int):
    with connect() as c:
        r = c.execute("SELECT * FROM testset WHERE id=?", (item_id,)).fetchone()
        return dict(r) if r else None


def test_item_for_request(request_id: int):
    with connect() as c:
        r = c.execute("SELECT * FROM testset WHERE from_request=?", (request_id,)).fetchone()
        return dict(r) if r else None


def delete_test_item(item_id: int) -> None:
    with connect() as c:
        c.execute("DELETE FROM testset_results WHERE item_id=?", (item_id,))
        c.execute("DELETE FROM testset WHERE id=?", (item_id,))


def add_test_result(item_id, engine, number, status, ai, deepfake, label, extra, error, source) -> None:
    with connect() as c:
        c.execute("INSERT INTO testset_results(item_id, engine, number, run_at, status, ai_score, deepfake_score, "
                  "label, extra, error, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (item_id, engine, number, now_utc().isoformat(), status, ai, deepfake, label,
                   json.dumps(extra) if extra else None, error, source))


def test_results_latest() -> dict[int, dict[str, dict]]:
    """{item_id: {engine: its latest answer}}"""
    out: dict[int, dict[str, dict]] = {}
    with connect() as c:
        for r in c.execute("SELECT * FROM testset_results ORDER BY id"):
            out.setdefault(r["item_id"], {})[r["engine"]] = dict(r)
    return out


# ---------- feedback ("did we get it right?") ----------

def add_feedback(request_id: int, user_id: str, truth: str, comment: str | None, keep_file: bool) -> None:
    with connect() as c:
        c.execute("DELETE FROM feedback WHERE request_id=? AND user_id=?", (request_id, user_id))  # latest wins
        c.execute("INSERT INTO feedback(request_id, created_at, user_id, truth, comment, keep_file) "
                  "VALUES (?,?,?,?,?,?)",
                  (request_id, now_utc().isoformat(), user_id, truth, comment or None, int(keep_file)))


def get_feedback(request_id: int):
    with connect() as c:
        r = c.execute("SELECT * FROM feedback WHERE request_id=? ORDER BY id DESC LIMIT 1", (request_id,)).fetchone()
        return dict(r) if r else None


def all_feedback() -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT f.*, r.verdict, r.kind, r.reason FROM feedback f JOIN requests r ON r.id=f.request_id "
            "ORDER BY f.id DESC")]
