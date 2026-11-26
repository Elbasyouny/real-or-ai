"""
Turn the raw signals into one of three verdicts: 'ai', 'real' or 'unclear'.

Rules (thresholds are settings, so you can tune them without code changes):
  1. Content Credentials say AI was used          -> ai
  2. Detector failed                              -> unclear
  3. deepfake score >= AI_THRESHOLD               -> ai (face swap)
  4. AI-generated score >= AI_THRESHOLD           -> ai
  5. both scores <= REAL_THRESHOLD                -> real
  6. anything in between                          -> unclear

We deliberately say "Likely real" only when the detector is quite sure, and the
reply text says "no signs found" rather than "this is real".
"""
from .config import settings


def decide(c2pa_info: dict, scores: dict | None) -> tuple[str, str]:
    """Returns (verdict, reason_key). Reason keys match texts.REASONS."""
    s = settings()
    if c2pa_info.get("found") and c2pa_info.get("ai"):
        return "ai", "ai_c2pa"
    if not scores:
        return "unclear", "failed"
    if scores["deepfake"] >= s.ai_threshold:
        return "ai", "deepfake"
    if scores["ai"] >= s.ai_threshold:
        return "ai", "ai_generated"
    if scores["ai"] <= s.real_threshold and scores["deepfake"] <= s.real_threshold:
        return "real", "real"
    return "unclear", "unclear"
