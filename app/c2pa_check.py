"""
Read C2PA "Content Credentials" from a file.

Content Credentials are a signed label some cameras and AI tools (e.g. OpenAI,
Adobe Firefly, Google) put inside files. If present and it says the media was
made by a "trained algorithm", that is a strong sign of AI.

Most re-shared files (TikTok, Instagram, WhatsApp) have NO credentials because
platforms often strip them, so "none found" is normal and says nothing either way.
"""
import json
import logging
from pathlib import Path

import c2pa

log = logging.getLogger(__name__)

# IPTC "digital source type" values that mean AI-generated or AI-composited media
AI_SOURCE_TYPES = ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia")


def read_credentials(path: Path) -> dict:
    """
    Returns a small summary:
      found      - True if the file has Content Credentials
      ai         - True if the credentials say AI was used
      generator  - the app/tool that wrote the credentials (e.g. "ChatGPT")
      signer     - who signed them (e.g. "OpenAI")
      validation - the library's validation state (e.g. "Valid", "Trusted", "Invalid")
      error      - set if the file could not be read
    """
    try:
        reader = c2pa.Reader.try_create(str(path))
    except Exception as exc:  # unreadable/unsupported file - not fatal
        log.info("C2PA read failed: %s", exc)
        return {"found": False, "error": str(exc)[:200]}
    if reader is None:
        return {"found": False}
    with reader:
        store = json.loads(reader.json())
    return summarize(store)


def summarize(store: dict) -> dict:
    """Pull the useful bits out of the (large) C2PA manifest store JSON."""
    manifests = store.get("manifests") or {}
    active = manifests.get(store.get("active_manifest") or "", {})

    generator = active.get("claim_generator")
    info = active.get("claim_generator_info")
    if isinstance(info, list) and info and isinstance(info[0], dict):
        generator = info[0].get("name") or generator
    signer = (active.get("signature_info") or {}).get("issuer")

    # Search the WHOLE store (including ingredients) for an AI source type
    text = json.dumps(store)
    ai = any(t in text for t in AI_SOURCE_TYPES)

    return {
        "found": True,
        "ai": ai,
        "generator": generator,
        "signer": signer,
        "validation": store.get("validation_state"),
    }


def short_text(info: dict) -> str:
    """One line for the admin page / log."""
    if info.get("error"):
        return "unreadable"
    if not info.get("found"):
        return "none"
    who = info.get("signer") or info.get("generator") or "unknown"
    return f"{'AI' if info.get('ai') else 'no AI marker'}; by {who}; {info.get('validation')}"


def display_name(info: dict) -> str | None:
    """A name to show the user, e.g. 'OpenAI'."""
    if not info.get("found"):
        return None
    return info.get("signer") or info.get("generator")
