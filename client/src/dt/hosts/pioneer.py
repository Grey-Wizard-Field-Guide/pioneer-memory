"""Pioneer's whole-document spool."""
import json
from pathlib import Path

from ..models import Row
from ._parts import Parts


def _text(value, parts):
    marker = parts.byte_marker(value)
    if marker is not None:
        return marker
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(_text(part, parts) for part in value)
    if isinstance(value, dict) and value.get("type") == "text":
        return _text(value.get("text", ""), parts)
    return "" if value is None else parts.dump(value)


def rows(transcript: Path) -> list[Row]:
    document = json.loads(transcript.read_text(encoding="utf-8"))
    parts, output = Parts(), []
    for i, m in enumerate(document["messages"]):
        value = _text(m["text"], parts)
        output.append(Row(seq=i, role=m["role"], kind=m["kind"], text=value,
                          ts=m.get("ts", ""), assets=parts.take(value)))
    return output
