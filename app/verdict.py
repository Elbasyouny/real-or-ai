"""
Turn the raw signals into a verdict ('ai', 'real' or 'unclear') and a confidence
('high', 'medium' or None).

Rules (thresholds are settings, so you can tune them without code changes):
  1. Content Credentials say AI was used            -> ai (high)
  1b. The file's hidden details name an AI tool      -> ai (high)
  2. Detector failed                                -> unclear
  3. deepfake score >= AI_THRESHOLD                 -> ai (face swap)
  4. AI-generated score >= AI_THRESHOLD             -> ai
  5. AI score <= REAL_THRESHOLD and
     deepfake score <= DEEPFAKE_REAL_THRESHOLD      -> real
  6. anything in between                            -> unclear

For videos the detector already combines the frames: the HIGHEST AI-generated
score (AI videos look AI in every frame) and the MEDIAN deepfake score (a real
face swap shows on most frames, so one noisy frame shouldn't decide).
Sightengine's docs say deepfake scores above 0.5 typically indicate a deepfake,
so "no sign" stops a little below that, at 0.4.
"""
from .config import settings


def decide(c2pa_info: dict, scores: dict | None,
           meta: dict | None = None) -> tuple[str, str, str | None]:
    """Returns (verdict, reason_key, confidence). Reason keys match texts.REASONS."""
    s = settings()
    if c2pa_info.get("found") and c2pa_info.get("ai"):
        return "ai", "ai_c2pa", "high"
    if meta and meta.get("ai_marker"):
        return "ai", "ai_metadata", "high"
    if not scores:
        return "unclear", "failed", None
    ai, df = scores["ai"], scores["deepfake"]
    if df >= s.ai_threshold:
        return "ai", "deepfake", "high" if df >= 0.95 else "medium"
    if ai >= s.ai_threshold:
        return "ai", "ai_generated", "high" if ai >= 0.95 else "medium"
    if ai <= s.real_threshold and df <= s.deepfake_real_threshold:
        return "real", "real", "high" if (ai <= 0.05 and df <= 0.25) else "medium"
    return "unclear", "unclear", None


# ---------- several engines ----------

def engine_label(ai: float, deepfake: float | None) -> str:
    """One engine's own answer by the same thresholds: 'ai', 'real' or 'unclear'."""
    s = settings()
    df = deepfake or 0.0
    if df >= s.ai_threshold or ai >= s.ai_threshold:
        return "ai"
    if ai <= s.real_threshold and df <= s.deepfake_real_threshold:
        return "real"
    return "unclear"


def decide_multi(c2pa_info: dict, results: list[dict], meta: dict | None = None,
                 kind: str = "image") -> tuple[str, str, str | None]:
    """
    Combine what every engine said. `results` items have "ai" (None if the engine
    failed), "deepfake" and "status" ('ok' / 'error' / 'busy').

      - Content Credentials or metadata naming an AI tool still win.
      - One engine answered: the single-engine rules above.
      - Several answered:
          some say AI and some say real          -> unclear ("engines disagree")
          all say AI / all say real              -> that, confidence high
          at least half say AI (rest unsure)     -> ai, medium (same for real)
          otherwise                              -> unclear
      - Text detection is the least reliable kind, so it is never "high".
    """
    ok = [r for r in results if r.get("ai") is not None]
    if not ok or len(ok) == 1:
        scores = {"ai": ok[0]["ai"], "deepfake": ok[0].get("deepfake") or 0.0} if ok else None
        verdict, reason, conf = decide(c2pa_info, scores, meta)
        if reason == "failed" and results and all(r.get("status") == "busy" for r in results):
            reason = "busy"
    else:
        verdict, reason, conf = decide(c2pa_info, None, meta)  # provenance first
        if reason == "failed":
            # An engine that says its own answer is low-confidence (e.g. "text too short")
            # counts as "not sure" instead of a full vote.
            labels = ["unclear" if (r.get("extra") or {}).get("low_confidence")
                      else engine_label(r["ai"], r.get("deepfake")) for r in ok]
            n, n_ai, n_real = len(labels), labels.count("ai"), labels.count("real")
            if n_ai and n_real:
                verdict, reason, conf = "unclear", "disagree", None
            elif n_ai == n:
                verdict, reason, conf = "ai", "engines_ai_all", "high"
            elif n_real == n:
                verdict, reason, conf = "real", "engines_real_all", "high"
            elif n_ai * 2 >= n:
                verdict, reason, conf = "ai", "engines_ai", "medium"
            elif n_real * 2 >= n:
                verdict, reason, conf = "real", "engines_real", "medium"
            else:
                verdict, reason, conf = "unclear", "unclear", None
    if kind == "text" and reason == "disagree" and max(r["ai"] for r in ok) >= 0.95:
        # Typical of a text written partly by a person and partly by AI
        reason = "partly_ai_text"
    if meta and meta.get("screenshot") and verdict == "real":
        # Screenshots lose the traces detectors look for, so "no AI found" means little
        verdict, reason, conf = "unclear", "screenshot", None
    if kind in ("audio", "text") and reason == "real":
        reason = "real_plain"  # "no face-swapping" makes no sense for a voice or a text
    if kind == "text" and conf == "high":
        conf = "medium"
    return verdict, reason, conf
