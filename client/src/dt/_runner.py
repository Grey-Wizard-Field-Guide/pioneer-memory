"""Drive pure post decisions with HTTP and persistence; no parsing or printing."""
from . import service, state
from .chain import chain
from .models import Cursor, Row
from .post import _Result, post


def run(rows: list[Row], envelope: dict, *, signature: list[int] | None = None,
        store_count: int | None = None) -> _Result:
    """Send what the store lacks of one piece, past its cursor.

    `store_count`, when the session-start check already asked the store, lets a piece the store holds in
    full be recorded without a request: its chain is adopted (not `verified`), so it can never justify a
    cut. Otherwise the store's cursor is asked and only the rows past it are posted."""
    session = envelope["session"]
    hashes = chain(rows)
    kept = state.read(session)
    if store_count is not None and kept is None and store_count == len(rows):
        state.write(session, envelope["writer"], Cursor(count=len(rows), hash=hashes[-1]), hashes,
                    signature=signature, verified=False)
        return _Result(cursor=Cursor(count=len(rows), hash=hashes[-1]), reset_reason="adopted")
    current = service.cursor(session)
    own = kept["chain"] if kept and kept.get("verified", True) else None
    prepared = set()

    def prepare(selected):
        for row in selected:
            if row.seq not in prepared:
                for asset in row.assets:
                    service.asset(asset.data, asset.kind, asset.mime)
                prepared.add(row.seq)

    decisions = post(rows, current, own, envelope, prepare=prepare)
    last = None
    try:
        delta = next(decisions)
        while True:
            try:
                accepted = service.intake(delta)
            except service.CursorMismatch as exc:
                delta = decisions.throw(exc)
                continue
            # Advance the generator first, so it validates the acknowledgement.
            finished = None
            try:
                next_delta = decisions.send(accepted)
            except StopIteration as stop:
                finished = stop.value
            last = accepted
            state.write(session, envelope["writer"], Cursor(count=accepted.count, hash=accepted.hash),
                        chain(rows[:accepted.count]), signature=signature if finished is not None else None)
            if finished is not None:
                return finished
            delta = next_delta
    except StopIteration as stop:
        # nothing to send: the store's cursor is this transcript's own — record it, confirmed
        if (last is None and rows and stop.value.cursor.count == len(rows) and stop.value.cursor.hash == hashes[-1]
                and (kept is None or not kept.get("verified", True) or kept["count"] != len(rows)
                     or (signature is not None and kept.get("signature") != signature))):
            state.write(session, envelope["writer"], stop.value.cursor, hashes, signature=signature)
        return stop.value
    finally:
        decisions.close()
