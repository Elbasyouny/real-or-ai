"""Tests for our own metadata checks (no API calls)."""
import os
import subprocess

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from app import meta_check
from app.verdict import decide


def _jpeg_with_exif(path, make="Apple", model="iPhone 15 Pro", software="17.1", gps=True):
    im = Image.new("RGB", (64, 48), (90, 120, 150))
    exif = Image.Exif()
    exif[271], exif[272], exif[305] = make, model, software
    exif[306] = "2026:11:20 14:02:00"
    if gps:
        exif[34853] = {1: "N", 2: (29.0, 22.0, 0.0), 3: "E", 4: (47.0, 59.0, 0.0)}  # a location
    im.save(path, "JPEG", exif=exif)
    return path


def test_camera_photo(tmp_path):
    info = meta_check.read_metadata(_jpeg_with_exif(tmp_path / "cam.jpg"), "image")
    assert info["camera"] == "Apple iPhone 15 Pro" and info["software"] == "17.1"
    assert info["taken"] == "2026:11:20 14:02:00" and info["ai_marker"] is None
    # GPS is never part of the results
    assert "29" not in meta_check.short_text(info) and "gps" not in str(info).lower()


def test_camera_name_not_repeated(tmp_path):
    info = meta_check.read_metadata(_jpeg_with_exif(tmp_path / "s.jpg", make="samsung", model="SM-S918B"), "image")
    assert info["camera"] == "samsung SM-S918B"
    info = meta_check.read_metadata(_jpeg_with_exif(tmp_path / "c.jpg", make="Canon", model="Canon EOS R6"), "image")
    assert info["camera"] == "Canon EOS R6"


def test_stable_diffusion_png(tmp_path):
    p = tmp_path / "sd.png"
    meta = PngInfo()
    meta.add_text("parameters", "a camel at sunset\nSteps: 30, Sampler: DPM++ 2M, CFG scale: 7, Seed: 123")
    Image.new("RGB", (64, 64)).save(p, pnginfo=meta)
    info = meta_check.read_metadata(p, "image")
    assert info["ai_marker"] == "Stable Diffusion settings" and info["where"] == "PNG text"
    assert decide({"found": False}, {"ai": 0.01, "deepfake": 0.0}, info) == ("ai", "ai_metadata", "high")


def test_ai_tool_in_exif_software(tmp_path):
    info = meta_check.read_metadata(_jpeg_with_exif(tmp_path / "m.jpg", make="", model="", software="Midjourney v7"), "image")
    assert info["ai_marker"] == "Midjourney"


def test_iptc_ai_label_in_xmp(tmp_path):
    p = tmp_path / "xmp.jpg"
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
           'Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/>'
           '</rdf:RDF></x:xmpmeta>')
    Image.new("RGB", (64, 48)).save(p, "JPEG", xmp=xmp.encode())
    assert meta_check.read_metadata(p, "image")["ai_marker"] == "AI label (IPTC)"


def test_ordinary_words_are_not_ai_markers(tmp_path):
    # Spanish "imagen" (image), Japanese "sora" (sky) and a "Firefly" photo title must not trigger
    for text in ("Imagen del cielo", "sora no iro", "Firefly over the lake", "Grok", "photo by Ali"):
        p = _jpeg_with_exif(tmp_path / "w.jpg", make="", model="", software=text)
        assert meta_check.read_metadata(p, "image")["ai_marker"] is None, text


def test_plain_file_has_nothing(tmp_path):
    p = tmp_path / "plain.jpg"
    Image.new("RGB", (64, 48)).save(p)
    info = meta_check.read_metadata(p, "image")
    assert info == {"ai_marker": None, "where": None, "camera": None, "software": None, "taken": None}  # no "screenshot" key
    assert meta_check.short_text(info) == "none"


def test_video_tags(tmp_path):
    p = tmp_path / "v.mp4"
    subprocess.run([os.environ.get("FFMPEG_PATH", "ffmpeg"), "-v", "error", "-f", "lavfi",
                    "-i", "testsrc=duration=1:size=64x48:rate=5", "-pix_fmt", "yuv420p",
                    "-metadata", "comment=Made with Sora", "-y", str(p)], check=True, timeout=60)
    assert meta_check.read_metadata(p, "video")["ai_marker"] == "Sora"
