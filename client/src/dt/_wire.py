"""The exact UTF-8 JSON encoding used for request sizing and transport."""
import json


def encode(body: dict) -> bytes:
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
