"""
The test set: photos, videos, voice notes and texts whose TRUE answer we know
(AI, partly AI / AI-edited, or real). We run every engine on them and count how
often each one is right, so later the site can trust the better engines more,
based on our own numbers instead of guesses.

Files live in DATA_DIR/testset/ and are NOT deleted after 24 hours like normal
checks, so only add files you own or whose owner agreed you can keep them.
Adding a past check copies the answers the engines already gave (no new cost).
"""
import json
import secrets
import shutil
import tempfile
import threading
from collections import Counter
from pathlib import Path

from . import c2pa_check, db, meta_check
from . import engines as engine_list
from .config import settings
from .detector import QUOTA_CODES, trim_borders
from .verdict import decide_multi, engine_label

TRUTHS = {"ai": "AI", "partly_ai": "Partly AI / AI-edited", "real": "Real"}
CATEGORIES = ["camera photo", "AI photo", "AI-edited photo", "screenshot", "AI room redesign",
              "real video", "AI video", "real voice", "AI voice", "human text", "AI text", "mixed text"]
SITE = "Site (all engines combined)"

_lock = threading.Lock()
progress = {"running": False, "done": 0, "total": 0}


def folder() -> Path:
    d = settings().data_dir / "testset"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _info(path: Path, kind: str) -> dict:
    """Our own free checks, read once when the item is added."""
    if kind == "text":
        return {"c2pa": {"found": False}, "meta": {"chars": len(path.read_text(encoding="utf-8").strip())}}
    return {"c2pa": c2pa_check.read_credentials(path), "meta": meta_check.read_metadata(path, kind)}


def add_file(src: Path, kind: str, truth: str, category: str = "", note: str = "",
             from_request: int | None = None) -> int:
    dest = folder() / f"{secrets.token_hex(8)}{src.suffix.lower()}"
    shutil.copyfile(src, dest)
    return db.add_test_item(kind, truth, category, note, str(dest),
                            json.dumps(_info(dest, kind), default=str), from_request)


def add_text(text: str, truth: str, category: str = "", note: str = "") -> int:
    dest = folder() / f"{secrets.token_hex(8)}.txt"
    dest.write_text(text.strip(), encoding="utf-8")
    return db.add_test_item("text", truth, category, note, str(dest),
                            json.dumps(_info(dest, "text"), default=str), None)


def label_of(ai: float, deepfake: float | None, extra: dict | None) -> str:
    """An engine's answer by our thresholds; 'not sure' if the engine said it wasn't confident."""
    if (extra or {}).get("low_confidence"):
        return "unclear"
    return engine_label(ai, deepfake)


def add_from_request(request_id: int, truth: str, category: str = "", note: str = "") -> int:
    """Copy a past check (its file and every engine's answer) into the test set. No API calls."""
    existing = db.test_item_for_request(request_id)
    if existing:
        db.update_test_item(existing["id"], truth=truth, category=category or existing["category"],
                            note=note or existing["note"])
        return existing["id"]
    row, review = db.get_request(request_id), db.get_review(request_id)
    if not row or not review or not review["media_path"] or not Path(review["media_path"]).exists():
        raise ValueError("That check's file has already been deleted")
    item_id = add_file(Path(review["media_path"]), row["kind"], truth, category, note, from_request=request_id)
    for e in db.engine_results_for([request_id]).get(request_id, []):
        if e["status"] == "busy":
            continue  # it didn't run: "run missing checks" will fill it in
        extra = json.loads(e["extra"]) if e["extra"] else None
        label = label_of(e["ai_score"], e["deepfake_score"], extra) if e["ai_score"] is not None else None
        db.add_test_result(item_id, e["engine"], e["number"], e["status"], e["ai_score"],
                           e["deepfake_score"], label, extra, e["error"], "imported")
    return item_id


# ---------- running the engines ----------

def missing() -> list[tuple[dict, engine_list.Engine]]:
    """(item, engine) pairs with no answer yet, for every engine that has a key (visitor switch ignored)."""
    latest = db.test_results_latest()
    out = []
    for item in db.test_items():
        for eng in engine_list.all_engines():
            if item["kind"] in eng.kinds:
                r = latest.get(item["id"], {}).get(eng.key)
                if r is None or r["status"] == "busy":
                    out.append((item, eng))
    return out


def estimate(pairs) -> dict:
    """Rough cost of running these pairs, per company (shown before anything is spent)."""
    usd, calls, se_ops = 0.0, Counter(), 0
    for item, eng in pairs:
        calls[eng.vendor] += 1
        if eng.key == "pangram":
            if item["kind"] == "text":
                words = len(Path(item["path"]).read_text(encoding="utf-8").split())
                usd += 0.05 * max(1, -(-words // 100))
            elif item["kind"] == "image":
                usd += 0.05
            elif item["kind"] == "video":
                usd += 0.05 * settings().video_api_seconds
        if eng.key == "sightengine":
            se_ops += engine_list.cost_of(item["kind"])
    return {"pairs": len(pairs), "calls": dict(calls), "pangram_usd": round(usd, 2), "sightengine_ops": se_ops}


def _run_one(item: dict, eng) -> None:
    path, kind = Path(item["path"]), item["kind"]
    info = json.loads(item["info"] or "{}")
    cost_kind = "video" if path.suffix.lower() in (".gif", ".webp") else kind
    if not eng.allows(cost_kind):
        db.add_test_result(item["id"], eng.key, eng.number, "busy", None, None, None, None, None, "run")
        return
    try:
        with tempfile.TemporaryDirectory() as tmp:
            send = path
            if kind == "image" and not (info.get("c2pa") or {}).get("found"):
                send = trim_borders(path, Path(tmp))
            out = eng.check(send, kind)
        ai = float(out["ai"])
        df = None if out.get("deepfake") is None else float(out["deepfake"])
        extra = {k: v for k, v in out.items() if k not in ("ai", "deepfake")} or None
        db.add_test_result(item["id"], eng.key, eng.number, "ok", ai, df, label_of(ai, df, extra),
                           extra, None, "run")
    except Exception as exc:
        code = getattr(exc, "code", None)
        status = "busy" if code in QUOTA_CODES or code == "quota" else "error"
        db.add_test_result(item["id"], eng.key, eng.number, status, None, None, None, None,
                           str(exc)[:300], "run")


def run_missing() -> bool:
    """Run every missing (item, engine) pair. Returns False if a run is already going."""
    if not _lock.acquire(blocking=False):
        return False
    try:
        pairs = missing()
        progress.update(running=True, done=0, total=len(pairs))
        for item, eng in pairs:
            _run_one(item, eng)
            progress["done"] += 1
    finally:
        progress["running"] = False
        _lock.release()
    return True


# ---------- scoring ----------

def outcome(truth: str, label: str | None) -> str:
    if label is None:
        return "errors"
    if truth in ("ai", "partly_ai"):
        return {"ai": "caught", "real": "missed"}.get(label, "unsure")
    return {"real": "correct", "ai": "false_alarm"}.get(label, "unsure")


def site_verdict(item: dict, results: dict) -> str | None:
    """What the site says when every engine runs (the owner's view)."""
    ok = [r for r in results.values() if r["status"] == "ok"]
    info = json.loads(item["info"] or "{}")
    if not ok and not (info.get("c2pa") or {}).get("ai") and not (info.get("meta") or {}).get("ai_marker"):
        return None
    res = [{"ai": r["ai_score"], "deepfake": r["deepfake_score"], "status": r["status"],
            "extra": json.loads(r["extra"]) if r["extra"] else None} for r in results.values()]
    return decide_multi(info.get("c2pa") or {"found": False}, res, info.get("meta") or {}, item["kind"])[0]


def scoreboard() -> dict:
    """{kind: [(name, counters, accuracy%)...]} - engines first (by number), the site last."""
    names = {e.key: f"Engine {e.number} · {e.vendor}" for e in engine_list.all_engines()}
    order = {e.key: e.number for e in engine_list.all_engines()}
    latest = db.test_results_latest()
    board: dict[str, dict[str, Counter]] = {}
    for item in db.test_items():
        res = latest.get(item["id"], {})
        answers = [(k, r["label"] if r["status"] == "ok" else None) for k, r in res.items() if r["status"] != "busy"]
        answers.append((SITE, site_verdict(item, res)))
        for key, label in answers:
            c = board.setdefault(item["kind"], {}).setdefault(key, Counter())
            c[outcome(item["truth"], label)] += 1
            if label is not None:
                c["ai_items" if item["truth"] != "real" else "real_items"] += 1
    out = {}
    for kind, rows in board.items():
        lines = []
        for key in sorted(rows, key=lambda k: (k == SITE, order.get(k, 99), k)):
            c = rows[key]
            answered = c["ai_items"] + c["real_items"]
            acc = round(100 * (c["caught"] + c["correct"]) / answered) if answered else None
            lines.append((names.get(key, key), c, acc))
        out[kind] = lines
    return out
