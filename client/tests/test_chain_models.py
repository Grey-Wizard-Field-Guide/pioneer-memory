from hashlib import sha256

import pytest
from pydantic import ValidationError

from dt.chain import chain, h_0
from dt.models import Accepted, Cursor, Delta, Row


def test_empty_chain():
    assert chain([]) == ["e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"]


def test_hash_encoding_and_prefixes():
    row = Row(seq=0, role="user", kind="message", text="héllo\n")
    expected = sha256(h_0.encode() + b"\x1fuser\x1fmessage\x1f" + "héllo\n".encode()).hexdigest()
    assert chain([row]) == [h_0, expected]
    assert chain([row.model_copy(update={"seq": 20, "ts": "changed"})]) == chain([row])
    assert chain([row, row])[:2] == chain([row])
    for key in ("role", "kind", "text"):
        assert chain([row.model_copy(update={key: "tool"})]) != chain([row])


def test_wire_aliases_and_defaults():
    row = Row(seq=0, role="user", kind="message", text="hi")
    delta = Delta(writer="pioneer", session="s", source="pioneer", cursor=Cursor(count=0, hash=h_0),
                  messages=[row], after=chain([row])[-1], **{"from": 0})
    body = delta.model_dump(by_alias=True)
    assert body["from"] == 0 and "from_" not in body
    assert body["title"] == body["project"] == body["created"] == row.ts == ""
    assert Accepted.model_validate(dict(session="s", received=1, count=1, hash=delta.after, job="j", **{"from": 0})).from_ == 0
    with pytest.raises(ValidationError):
        Row(seq=0, role="developer", kind="message", text="bad")
