"""Pure running hash, BRIEF section 6.1."""
from hashlib import sha256

from .models import Row

h_0 = sha256(b"").hexdigest()
assert h_0 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def chain(rows: list[Row]) -> list[str]:
    hashes = [h_0]
    for row in rows:
        payload = "\x1f".join((hashes[-1], row.role, row.kind, row.text))
        hashes.append(sha256(payload.encode("utf-8")).hexdigest())
    return hashes
