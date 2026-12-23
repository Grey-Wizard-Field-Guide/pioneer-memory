"""Decode embedded bytes locally and collect row-scoped assets without I/O."""
import base64
import json
import hashlib
from urllib.parse import unquote_to_bytes

from ..models import Asset


IMAGE_TYPES = {"image", "input_image", "output_image"}


class Unreadable(ValueError):
    """A transcript that cannot be read as JSON lines: its reason names the line (B4 D, the dev proof)."""


def read_events(path) -> list[dict]:
    """A JSON-lines transcript's events, one per line.

    Lines are split on "\n" only: `str.splitlines` also splits on U+2028, U+2029 and U+0085, which a
    transcript may hold raw inside a JSON string, and that cut real transcripts mid-string ("Unterminated
    string"). A last line with no newline after it that is not JSON yet is the line the host is writing
    now: it is left for next time, when the file has grown. Any other line that is not JSON makes the
    file unreadable, with the line named."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise Unreadable(f"not UTF-8 at byte {exc.start}") from exc
    lines = text.split("\n")
    complete = text.endswith("\n")
    events = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise Unreadable(f"line {i + 1} is JSON but not an object")
            events.append(event)
        except json.JSONDecodeError as exc:
            if i == len(lines) - 1 and not complete:
                break
            raise Unreadable(f"line {i + 1} of {len(lines) - (1 if complete else 0)} is not JSON ({exc.msg} at column {exc.colno})") from exc
    return events


def byte_marker(value, assets):
    kind, mime, encoded = None, "application/octet-stream", None
    if isinstance(value, str) and value.startswith("data:"):
        encoded = value
    elif isinstance(value, dict):
        typ = value.get("type", "unknown")
        if not isinstance(typ, str):        # a payload whose `type` is itself an object (seen in real Codex files)
            typ = "unknown"
        source = value.get("source")
        source = source if isinstance(source, dict) else {}
        if typ in IMAGE_TYPES or typ == "document" or "data" in source:
            kind = "image" if typ in IMAGE_TYPES else typ
            mime = value.get("media_type", source.get("media_type")) or mime
            encoded = source.get("data", value.get("data"))
            if encoded is None and ("data" in source or "data" in value):
                raise ValueError("asset data must be a base64 string or data URL")
            if encoded is None:
                encoded = value.get("image_url", value.get("url", source.get("url")))
                if isinstance(encoded, dict):
                    encoded = encoded.get("url")
                if not isinstance(encoded, str) or not encoded.startswith("data:"):
                    # A host can record an image placeholder with no embedded bytes.
                    return None
    if encoded is None:
        return None
    if not isinstance(encoded, str):
        raise ValueError("asset data must be a base64 string or data URL")
    if encoded.startswith("data:"):
        header, separator, payload = encoded[5:].partition(",")
        if not separator:
            raise ValueError("asset data URL has no comma")
        fields = header.split(";")
        mime = fields[0] or mime
        decoded = unquote_to_bytes(payload)
        data = base64.b64decode(decoded, validate=True) if "base64" in fields[1:] else decoded
        kind = kind or ("image" if mime.startswith("image/") else "document" if mime == "application/pdf" else mime.split("/", 1)[0] if "/" in mime else "unknown")
    else:
        data = base64.b64decode(encoded, validate=True)
    kind = kind or "unknown"
    marker = f"[{kind} sha256:{hashlib.sha256(data).hexdigest()}]"
    assets.append(Asset(data, kind, mime, marker))
    return marker


def without_bytes(value, assets):
    marker = byte_marker(value, assets)
    if marker is not None:
        return marker
    if isinstance(value, list):
        return [without_bytes(part, assets) for part in value]
    if isinstance(value, dict):
        return {key: without_bytes(part, assets) for key, part in value.items()}
    return value


def dump(value, assets):
    cleaned = without_bytes(value, assets)
    return cleaned if isinstance(cleaned, str) and cleaned != value else json.dumps(cleaned, ensure_ascii=False)


class Parts:
    def __init__(self):
        self.assets = []

    def byte_marker(self, value):
        return byte_marker(value, self.assets)

    def dump(self, value):
        return dump(value, self.assets)

    def take(self, text):
        assets, self.assets = self.assets, []
        return [asset for asset in assets if asset.marker in text]
