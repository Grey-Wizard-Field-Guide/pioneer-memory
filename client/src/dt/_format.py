"""Pure, shared rendering of the service's answers. No interpretation or I/O."""
from .models import Expressed, Searched


def search(answer: Searched) -> str:
    blocks = []
    for hit in answer.hits:
        if hit.kind == "point":
            heading = f"point  {hit.id}"
        else:
            span = f"seq {hit.seq}" if hit.kind == "beat" else f"beats {hit.lo}–{hit.hi}"
            heading = f"{hit.kind:<6} session {hit.session}  rank {hit.rank}  {span}"
        heading += f"       distance {hit.distance:.4f}"
        blocks.append(heading + "\n  " + hit.text.replace("\n", "\n  "))
    return "\n\n".join(blocks) if blocks else "no hits"


def express(answer: Expressed) -> str:
    header = (f"run {answer.run}  beats {answer.window[0]}–{answer.window[1]}  "
              f"slots {answer.slots}  served from {answer.served_from}  {answer.ms} ms")
    return header + "\n\n" + answer.text


def _search_args(scope: str, k: int) -> None:
    if scope not in ("tiles", "points", "both"):
        raise ValueError("scope must be tiles, points, or both")
    if not 1 <= k <= 50:
        raise ValueError("k must be between 1 and 50")


def _express_args(budget: int, focus: str) -> None:
    if budget <= 0:
        raise ValueError("budget must be positive")
    if focus not in ("recent", "uniform"):
        raise ValueError("focus must be recent or uniform")
