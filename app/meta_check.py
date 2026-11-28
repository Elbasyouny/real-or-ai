"""
Our own free checks: read the file's hidden details (metadata) on our server.

What we look for:
  - Traces AI tools leave behind: Stable Diffusion / ComfyUI settings saved in
    PNG files, generator names (Midjourney, DALL-E, Firefly, Sora...) and the
    IPTC "made by a trained algorithm" label in XMP or video tags.
  - Camera details (make, model, date taken) and editing software.

How we use it:
  - An AI trace is strong evidence -> "Likely AI" (people rarely add these by hand).
  - Camera details are only SUPPORTING evidence: they are shown to the user but
    never override the detector, because metadata is easy to fake or strip.

Privacy: we never read GPS location into results, and never store or show it.
Most re-shared files (TikTok, Instagram, WhatsApp) have no metadata left, which
is normal and says nothing either way.
"""
import logging
import re
import subprocess
from pathlib import Path

from .config import settings

log = logging.getLogger(__name__)

# Names that only appear in files made or touched by AI generators.
AI_MARKERS = {
    "trainedalgorithmicmedia": "AI label (IPTC)",
    "compositewithtrainedalgorithmicmedia": "AI label (IPTC)",
    "midjourney": "Midjourney", "dall-e": "DALL-E", "dall·e": "DALL-E", "dalle": "DALL-E",
    "stable diffusion": "Stable Diffusion", "stablediffusion": "Stable Diffusion",
    "comfyui": "ComfyUI", "automatic1111": "Stable Diffusion (AUTOMATIC1111)",
    # Only specific phrases: plain words like "imagen" (Spanish for image) or
    # "sora" (Japanese for sky) could appear in normal photos' descriptions.
    "novelai": "NovelAI", "adobe firefly": "Adobe Firefly",
    "leonardo.ai": "Leonardo.Ai", "ideogram": "Ideogram", "dreamina": "Dreamina",
    "runway gen": "Runway", "openai sora": "Sora", "made with sora": "Sora",
    "google veo": "Google Veo", "google imagen": "Google Imagen", "kling ai": "Kling", "hailuo ai": "Hailuo",
    "pika labs": "Pika", "chatgpt": "ChatGPT", "gpt-4o": "ChatGPT", "grok imagine": "Grok",
    "made with ai": "AI label", "ai generated": "AI label", "ai-generated": "AI label",
    "imagined with ai": "Meta AI",
}
_MARKER_RE = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(k) for k in AI_MARKERS) + r")(?![a-z0-9])")

# PNG text keys written by Stable Diffusion tools (the prompt and settings)
SD_PNG_KEYS = ("parameters", "prompt", "workflow", "sd-metadata", "invokeai_metadata")


def _find_marker(text: str) -> str | None:
    m = _MARKER_RE.search(text.lower())
    return AI_MARKERS[m.group(1)] if m else None


def _clean(value) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8", "ignore")
    return " ".join(str(value).replace("\x00", " ").split())[:80]


def _xmp_text(path: Path) -> str:
    """The XMP block (an XML description some apps embed), as plain text."""
    data = path.read_bytes()[: 8 * 1024 * 1024]
    start = data.find(b"<x:xmpmeta")
    if start == -1:
        return ""
    end = data.find(b"</x:xmpmeta>", start)
    return data[start:end if end != -1 else start + 200_000].decode("utf-8", "ignore")


def read_image(path: Path) -> dict:
    from PIL import ExifTags, Image

    out: dict = {"ai_marker": None, "where": None, "camera": None, "software": None, "taken": None}
    try:
        with Image.open(path) as im:
            # 1. PNG text chunks (Stable Diffusion & co. save their settings here)
            for key, value in (im.info or {}).items():
                if not isinstance(value, (str, bytes)):
                    continue
                text = _clean(value)
                if key.lower() in SD_PNG_KEYS and ("steps" in text.lower() or "sampler" in text.lower()
                                                   or "seed" in text.lower() or key.lower() == "workflow"):
                    out.update(ai_marker="Stable Diffusion settings", where="PNG text")
                    break
                hit = _find_marker(f"{key} {text}")
                if hit:
                    out.update(ai_marker=hit, where="PNG text")
                    break
            # 2. EXIF (camera, software, date) - GPS is deliberately ignored
            exif = im.getexif()
            make, model = _clean(exif.get(271, "")), _clean(exif.get(272, ""))
            software = _clean(exif.get(305, ""))
            sub = exif.get_ifd(ExifTags.IFD.Exif) if exif else {}
            taken = _clean(sub.get(36867, "") or exif.get(306, ""))
            if model:
                out["camera"] = model if make and make.split()[0].lower() in model.lower() else f"{make} {model}".strip()
            out["software"] = software or None
            out["taken"] = taken or None
            # iPhone screenshots write "Screenshot" into EXIF UserComment
            comment = sub.get(37510, b"")
            comment = comment.decode("latin-1", "ignore") if isinstance(comment, bytes) else str(comment)
            if "screenshot" in comment.lower() or "screenshot" in software.lower():
                out["screenshot"] = True
            if not out["ai_marker"]:
                hit = _find_marker(" ".join([software, _clean(exif.get(270, "")), _clean(exif.get(315, ""))]))
                if hit:
                    out.update(ai_marker=hit, where="EXIF")
    except Exception as exc:
        log.info("Image metadata read failed: %s", exc)
    # 3. XMP (includes the IPTC "digital source type" AI label)
    if not out["ai_marker"]:
        try:
            hit = _find_marker(_xmp_text(path))
            if hit:
                out.update(ai_marker=hit, where="XMP")
        except Exception as exc:
            log.info("XMP read failed: %s", exc)
    return out


def read_video(path: Path) -> dict:
    """Video tags as printed by ffmpeg (e.g. com.apple.quicktime.model : iPhone 15 Pro)."""
    out: dict = {"ai_marker": None, "where": None, "camera": None, "software": None, "taken": None}
    try:
        text = subprocess.run([settings().ffmpeg_path, "-hide_banner", "-i", str(path)],
                              capture_output=True, text=True, errors="replace", timeout=30).stderr
    except Exception as exc:
        log.info("Video metadata read failed: %s", exc)
        return out
    tags: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"\s+([A-Za-z0-9_.\-]+)\s*:\s(.+)$", line)
        if m and m.group(1).lower() not in ("duration", "stream", "location", "location-eng",
                                            "com.apple.quicktime.location.iso6709"):
            tags.setdefault(m.group(1).lower(), _clean(m.group(2)))
    make = tags.get("com.apple.quicktime.make") or tags.get("com.android.manufacturer") or tags.get("make", "")
    model = tags.get("com.apple.quicktime.model") or tags.get("com.android.model") or tags.get("model", "")
    if model:
        out["camera"] = model if make and make.split()[0].lower() in model.lower() else f"{make} {model}".strip()
    out["software"] = tags.get("com.apple.quicktime.software") or tags.get("software") or None
    out["taken"] = tags.get("com.apple.quicktime.creationdate") or tags.get("creation_time") or None
    hit = _find_marker(" ".join(f"{k} {v}" for k, v in tags.items()))
    if hit:
        out.update(ai_marker=hit, where="video tags")
    return out


def read_metadata(path: Path, kind: str) -> dict:
    return read_video(path) if kind in ("video", "audio") else read_image(path)


def short_text(info: dict) -> str:
    """One line for the admin page / log."""
    parts = []
    if info.get("ai_marker"):
        parts.append(f"AI trace: {info['ai_marker']} ({info.get('where')})")
    if info.get("camera"):
        parts.append(f"camera: {info['camera']}")
    if info.get("software"):
        parts.append(f"software: {info['software']}")
    if info.get("taken"):
        parts.append(f"taken: {info['taken']}")
    if info.get("screenshot"):
        parts.append("SCREENSHOT")
    return "; ".join(parts) or "none"
