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
