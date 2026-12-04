# Real or AI? · حقيقي أم ذكاء اصطناعي؟

**A multi-engine checker that tells you whether a photo, video, voice note or text was likely made
by AI, built for Kuwait and the Gulf, in Arabic and English.** *(Beta)*

Instead of trusting one detector, every check is sent to several independent AI-detection services
("engines"). The user sees what **each engine** said, plus one combined verdict: **Likely AI**,
**Likely real**, **Unclear**, or for text, **Possibly partly written by AI**. When the engines
disagree, the site says so instead of guessing.

> Status: working beta, tested with friends and family. Not affiliated with any of the detection
> providers it can connect to.

## What it does

- **Four kinds of checks:** photos (incl. animated GIF/WebP), videos, voice notes (WhatsApp `.opus`,
  `.m4a`, `.mp3`...) and pasted text.
- **Engine panel:** each engine's score shown as "Engine 1, Engine 2..." (provider names stay
  private), with a combined verdict:
  all agree → high confidence · some say AI and some say real → *Unclear* · an engine that reports
  low confidence doesn't count as a vote · text is never "high confidence".
- **Our own free checks first:** C2PA *Content Credentials* (e.g. "made with ChatGPT"), and hidden
  metadata that names an AI tool (Stable Diffusion settings, Midjourney, IPTC "AI" labels). GPS
  data is never read.
- **Built for real-world uploads:** screenshots are detected and never called "real", black bars
  are trimmed before analysis, long videos are cut to a short clip, voice notes are converted for
  each engine.
- **Arabic & English** with full right-to-left layout, chosen automatically from the phone's language.
- **Privacy by default:** no account, no tracking scripts, no third-party fonts; files are deleted
  after 24 hours (or immediately by the user); visitors are anonymous IDs.
- **Owner tools:** admin review of every check, daily stats and repeat users, CSV export, private
  *tester links* (every engine for one person, for a limited time), budget guards per engine.
- **Test set & scoreboard:** add examples whose true answer is known, run every engine on them, and
  see how often each one is right per type, to decide which engines to trust more.
- **Fair-use controls:** free checks per person per day, a site-wide daily cap, and a
  "would you pay?" page that measures demand without charging anyone.

## How a check works

```
upload / paste
   │
   ├─ 1. our own checks: Content Credentials (C2PA) + metadata + screenshot detection
   ├─ 2. each engine that may run for this person (cost and plan limits checked first)
   │       photo → engines 1-3   video → 1-3   voice → 2, 4   text → 2, 3, 5
   ├─ 3. combine: provenance wins → agreement → disagreement = Unclear
   └─ 4. result page (live progress, engine panel, reverse-image-search links, delete button)
```

| Engine | Checks | Code |
|---|---|---|
| 1 · Sightengine | photo, video frames | `app/detector.py` |
| 2 · AI or Not | photo, video, voice, text | `app/detector.py` |
| 3 · Pangram | photo, video, text | `app/detector.py` |
| 4 · Vosco | voice | `app/detector.py` |
| 5 · Sapling | text | `app/detector.py` |

Each engine needs your own API key, and you must follow that provider's terms. Several providers
only allow your *own* use on their cheaper plans, so every engine has a switch: it runs for all
visitors only when its plan allows it; otherwise only for the logged-in owner.

## Tech

Python 3.12 · FastAPI · Jinja2 · SQLite · ffmpeg · Pillow · c2pa-python · httpx. No JavaScript
framework, no build step: server-rendered pages with a little vanilla JS. **117 automated tests.**

| File | What it does |
|---|---|
| `app/main.py` | Pages, uploads, result page, admin, tester links, test set pages |
| `app/worker.py` | Runs one check in the background; deletes old files |
| `app/engines.py` | Which engines run for a check (visitor or owner), budgets |
| `app/detector.py` | The engine API clients; video frames/clips, voice conversion, border trimming |
| `app/verdict.py` | How engine answers become one verdict |
| `app/c2pa_check.py`, `app/meta_check.py` | Content Credentials and metadata checks |
| `app/testset.py` | Known-answer examples, engine scoreboard |
| `app/texts.py` | Every word on the site, in Arabic and English |
| `app/db.py` | SQLite log (anonymous IDs only) |

## Run it yourself

No API keys needed to try it: the `fake` detector returns test scores.

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # macOS/Linux: .venv/bin/pip
cp .env.example .env                               # then set DETECTOR=fake and ADMIN_PASSWORD
.venv/Scripts/python -m uvicorn app.main:app --port 8000
```

Open http://localhost:8000. Admin: `/admin`. ffmpeg must be installed for videos and voice notes.
Real engines: add keys on `/admin/engines` (saved to `.env`, which is never committed).

Tests:

```bash
.venv/Scripts/pip install -r requirements-dev.txt
.venv/Scripts/python -m pytest -q
```

## Honest limits

No AI detector is 100% accurate, and this project says so on every result. Short texts, screenshots
and AI-*edited* real photos (e.g. AI room makeovers) are the hardest cases; that's why results show
every engine, use "Unclear" generously, and the test set exists to measure where each engine fails.

## Author

Built by **Mohammed**, Kuwait.

© 2026 Mohammed. All rights reserved. The code is public so people can see the work; please ask
before reusing it. It is provided "as is", without any warranty, and the author is not liable for
any use of it.
