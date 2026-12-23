"""Pure cursor decisions. Yield a delta; receive its acknowledgement or refusal."""
from collections.abc import Generator
from dataclasses import dataclass, field

from ._wire import encode
from .chain import chain
from .models import Accepted, Cursor, Delta, Row
from .service import CursorMismatch, Diverged, ServiceError


SLICE_BYTES = 1_000_000


@dataclass
class _Result:
    cursor: Cursor
    accepted: list[Accepted] = field(default_factory=list)
    reset_reason: str = ""
    rebased: bool = False


def post(rows: list[Row], cursor: Cursor, kept: list[str] | None,
         envelope: dict, *, prepare=None) -> Generator[Delta, Accepted, _Result]:
    """Decide section 6 without printing or transcript parsing.

    Optional prepare receives the selected tail before any cut or slice; the runner
    owns its asset I/O. With no callback these decisions remain pure.

    The caller sends Accepted, or throws CursorMismatch into the generator.
    A single rebase budget covers this entire invocation, including cut and tail.
    """
    hashes = chain(rows)
    n = len(rows)
    row_sizes = [len(encode(row.model_dump())) for row in rows]
    if [row.seq for row in rows] != list(range(n)):
        raise ValueError("normalized rows must be numbered from zero without gaps")
    result = _Result(cursor=cursor)
    while True:
        current = result.cursor
        if current.count < 0:
            raise ServiceError("protocol", "service cursor count is negative")
        try:
            cut = False
            if current.count == 0:
                start = 0
            elif current.count <= n and hashes[current.count] == current.hash:
                start = current.count
            else:
                # B4 D4: raw is permanent. A cut is made only to replace rows this client itself posted
                # (its kept chain reaches the store's cursor), and the service keeps the replaced rows
                # aside. Rows it cannot show it posted — another writer's, an older reader's — are never
                # cut: nothing is sent and the store keeps what it holds.
                cut = True
                if kept is None or len(kept) != current.count + 1 or kept[-1] != current.hash:
                    raise Diverged("diverged", "the store holds rows this transcript no longer has, and this "
                                   "client did not post them; nothing sent, the store keeps them",
                                   {"service_cursor": current.model_dump(), "rows": n})
                else:
                    # c[i] covers i rows: first unequal c[i] means retain i-1.
                    start = min(len(kept) - 1, n)
                    for i, (old, new) in enumerate(zip(kept, hashes)):
                        if old != new:
                            start = max(0, i - 1)
                            break
                    start = min(start, n, current.count)
            if prepare is not None:
                prepare(rows[start:])
            if cut:
                request = Delta(**envelope, cursor=current, messages=[], after=hashes[start], **{"from": start})
                accepted = yield request
                _check(request, accepted)
                result.accepted.append(accepted)
                result.cursor = Cursor(count=accepted.count, hash=accepted.hash)
                kept = hashes[:accepted.count + 1]
            while start < n:
                request = Delta(**envelope, cursor=result.cursor, messages=[], after=hashes[start], **{"from": start})
                # Full empty envelope, then exact row bytes and array commas.
                # Replacing `after` does not change size: chain hashes are fixed-width.
                size = len(encode(request.model_dump(by_alias=True)))
                end = start
                while end < n:
                    added = row_sizes[end] + (1 if end > start else 0)
                    if end > start and size + added >= SLICE_BYTES:
                        break
                    size += added
                    end += 1
                request.messages = rows[start:end]
                request.after = hashes[end]
                accepted = yield request
                _check(request, accepted)
                result.accepted.append(accepted)
                result.cursor = Cursor(count=accepted.count, hash=accepted.hash)
                kept = hashes[:accepted.count + 1]
                start = accepted.count
            return result
        except CursorMismatch as exc:
            exc.client_cursor = result.cursor
            if result.rebased:
                raise
            result.cursor = Cursor.model_validate(exc.detail["service_cursor"])
            result.rebased = True


def _check(request: Delta, answer: Accepted) -> None:
    if (answer.session != request.session or answer.from_ != request.from_
            or answer.received != len(request.messages)
            or answer.count != request.from_ + len(request.messages) or answer.hash != request.after):
        raise ServiceError("protocol", "accepted cursor disagrees with the submitted delta")
