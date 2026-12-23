from dt.chain import chain
from dt.models import Row
from dt import service


def messages(n=5):
    return [Row(seq=i, role="user", kind="message", text=f"row {i}", ts=f"2026-09-14T10:00:{i:02}Z") for i in range(n)]


def intakes(mock):
    return [request for request in mock.requests if request["path"] == "/intake/session"]


def assert_held(mock, session, expected):
    assert mock.sessions.get(session, []) == [row.model_dump() for row in expected]
    current = service.cursor(session)
    assert (current.count, current.hash) == (len(expected), chain(expected)[-1])
