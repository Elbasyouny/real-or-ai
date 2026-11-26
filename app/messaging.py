"""
Talking to WhatsApp.

All WhatsApp-specific code lives here, behind 5 small methods:
    verify()         - check the incoming webhook really came from the provider
    parse()          - turn the webhook into an `Inbound` message
    download()       - save the user's media file to disk
    delete_remote()  - delete the provider's copy of the media
    send()           - send a text message

Now: Twilio (sandbox, then a real Twilio WhatsApp number).
Later: add a `MetaCloudMessenger` class with the same 5 methods for the official
WhatsApp Business Cloud API, and set MESSAGING_PROVIDER=meta.
"""
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from .config import settings

log = logging.getLogger(__name__)


class TooLarge(Exception):
    pass


@dataclass
class Inbound:
    sender: str                      # e.g. "whatsapp:+96550000000"
    text: str
    message_id: str
    media: list[tuple[str, str]] = field(default_factory=list)  # (url, content_type)


def parse_twilio_form(form: dict) -> Inbound:
    """Twilio sends From, Body, MessageSid, NumMedia, MediaUrl0, MediaContentType0..."""
    n = int(form.get("NumMedia", "0") or 0)
    media = [(form[f"MediaUrl{i}"], form.get(f"MediaContentType{i}", ""))
             for i in range(n) if form.get(f"MediaUrl{i}")]
    return Inbound(sender=form.get("From", ""), text=form.get("Body", "") or "",
                   message_id=form.get("MessageSid", ""), media=media)


class TwilioMessenger:
    def __init__(self, account_sid: str, auth_token: str, from_number: str):
        from twilio.request_validator import RequestValidator
        from twilio.rest import Client

        self.sid, self.token, self.from_number = account_sid, auth_token, from_number
        self.validator = RequestValidator(auth_token)
        self.client = Client(account_sid, auth_token)

    def verify(self, url: str, form: dict, signature: str) -> bool:
        """Twilio signs every webhook with your Auth Token. Reject anything unsigned."""
        return bool(signature) and self.validator.validate(url, form, signature)

    def parse(self, form: dict) -> Inbound:
        return parse_twilio_form(form)

    def download(self, url: str, dest: Path, max_bytes: int) -> int:
        """Stream the file to disk (Twilio media URLs need your Twilio login)."""
        size = 0
        with httpx.stream("GET", url, auth=(self.sid, self.token),
                          follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise TooLarge()
                    f.write(chunk)
        return size

    def delete_remote(self, url: str) -> None:
        """Twilio keeps media until you delete it, so we delete it right away."""
        api_url = url if url.endswith(".json") else url + ".json"
        r = httpx.delete(api_url, auth=(self.sid, self.token), timeout=30)
        if r.status_code not in (204, 404):
            log.warning("Could not delete Twilio media (HTTP %s)", r.status_code)

    def send(self, to: str, text: str) -> None:
        self.client.messages.create(from_=self.from_number, to=to, body=text[:1600])


class FakeMessenger:
    """
    For tests and local demos. 'Sends' by appending to data/outbox.jsonl, and
    'downloads' media from a local file path or a plain http URL.
    """

    def __init__(self):
        self.sent: list[tuple[str, str]] = []

    def verify(self, url: str, form: dict, signature: str) -> bool:
        return True

    def parse(self, form: dict) -> Inbound:
        return parse_twilio_form(form)  # same form fields as Twilio

    def download(self, url: str, dest: Path, max_bytes: int) -> int:
        if url.startswith("http"):
            data = httpx.get(url, timeout=30).content
            if len(data) > max_bytes:
                raise TooLarge()
            dest.write_bytes(data)
        else:
            if Path(url).stat().st_size > max_bytes:
                raise TooLarge()
            shutil.copyfile(url, dest)
        return dest.stat().st_size

    def delete_remote(self, url: str) -> None:
        pass

    def send(self, to: str, text: str) -> None:
        self.sent.append((to, text))
        outbox = settings().data_dir / "outbox.jsonl"
        with outbox.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"to": to, "text": text}, ensure_ascii=False) + "\n")


def get_messenger():
    s = settings()
    if s.messaging_provider == "fake":
        return FakeMessenger()
    if s.messaging_provider == "twilio":
        if not (s.twilio_account_sid and s.twilio_auth_token):
            raise RuntimeError("TWILIO_ACCOUNT_SID / TWILIO_AUTH_TOKEN are not set")
        return TwilioMessenger(s.twilio_account_sid, s.twilio_auth_token, s.twilio_whatsapp_from)
    raise RuntimeError(f"Unknown MESSAGING_PROVIDER: {s.messaging_provider}")
