# Real or AI?

A small website (WhatsApp later) where people upload a photo or video and get a verdict:
**Likely AI**, **Likely real** or **Unclear**, in Arabic or English.

How a check works:
1. Read any C2PA Content Credentials in the file (`app/c2pa_check.py`).
2. Send the image, or 3 frames of a video, to Sightengine's AI-generated and deepfake models (`app/detector.py`).
3. Turn the scores into a verdict (`app/verdict.py`, thresholds in `.env`).
4. Keep the file for 24 hours so you can review it on `/admin`, then delete it automatically (`app/worker.py`).

## Files
| File | What it does |
|---|---|
| `app/main.py` | Web pages, the upload, the admin page, the stats |
| `app/worker.py` | Runs one check in the background; deletes old media |
| `app/detector.py` | Sightengine API calls and video frame sampling (ffmpeg) |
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
