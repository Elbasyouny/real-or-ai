# Real or AI?

A small website (WhatsApp later), in **beta**, where people check a photo, video, voice
recording or text and get a verdict: **Likely AI**, **Likely real** or **Unclear**, in Arabic or
English, plus what each detection engine said ("Engine 1", "Engine 2"; company names are never
shown to visitors).

How a check works:
1. Read any C2PA Content Credentials and hidden details in the file (`app/c2pa_check.py`, `app/meta_check.py`).
2. Ask each engine that may run for this person (`app/engines.py`):
   Engine 1 = Sightengine (photos, video frames), Engine 2 = AI or Not (photos, video, voice, text),
   Engine 3 = Pangram (photos, video, text), Engine 4 = Vosco (voice), Engine 5 = Sapling (text).
   An engine whose plan is "own use only" runs only for the logged-in owner.
3. Combine the answers into one verdict (`app/verdict.py`): all agree -> high confidence,
   some say AI and some say real -> Unclear. Text is never "high" (least reliable kind).
4. Keep the file for 24 hours so you can review it on `/admin`, then delete it automatically (`app/worker.py`).

Engine keys and switches: `/admin/engines` (saved in `.env`).

## Files
| File | What it does |
|---|---|
| `app/main.py` | Web pages, the upload, the admin page, the stats |
| `app/worker.py` | Runs one check in the background; deletes old media |
| `app/engines.py` | Which engines run for a check (visitor or owner), plan budgets |
| `app/detector.py` | Sightengine and AI or Not API calls; video frames, clips and voice conversion (ffmpeg) |
| `app/c2pa_check.py` | Reads Content Credentials |
| `app/verdict.py` | Verdict rules |
| `app/texts.py` | Every message, in Arabic and English |
| `app/db.py` | The SQLite log (anonymous ids only) |
| `app/messaging.py` | WhatsApp (Twilio) support, ready for the next step |

## Run on this PC
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000 --no-access-log
```
Then open http://localhost:8000. The admin page is at `/admin` (user name `admin`).

Settings and keys live in `.env`, which never goes to GitHub. `.env.example` lists every setting.

## Tests
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```
