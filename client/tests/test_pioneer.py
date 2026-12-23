import json

from dt.hosts.pioneer import rows


def test_parity(parity):
    parity("pioneer", rows)


def test_stopped_turn(tmp_path):
    path = tmp_path / "spool.json"
    path.write_text(json.dumps({"messages": [dict(role="user", kind="message", text="hello", assets=["not a row"]),
                                           dict(role="meta", kind="turn_stopped", text="error", ts="now")]}))
    result = rows(path)
    assert [r.model_dump() for r in result] == [dict(seq=0, role="user", kind="message", text="hello", ts=""),
                                               dict(seq=1, role="meta", kind="turn_stopped", text="error", ts="now")]
