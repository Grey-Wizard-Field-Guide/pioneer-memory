"""Wire models for the Memory Service HTTP API; no parsing or I/O."""
from dataclasses import dataclass
import os
import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

Role = Literal["user", "assistant", "tool", "system", "meta", "mail"]

FLAG_STRUCTURED_ROLES = "DT_FLAG_STRUCTURED_ROLES"
_FLAG_OFF_VALUES = ("0", "false", "no", "off")


def flag_default_on(name: str) -> bool:
    """Whether a default-ON feature flag is active (ON when unset/empty; OFF on 0, false, no, or off)."""
    return os.environ.get(name, "").strip().lower() not in _FLAG_OFF_VALUES


def structured_roles() -> bool:
    """Whether DT_FLAG_STRUCTURED_ROLES is on for external CLI writers (read on every call; on by default)."""
    return flag_default_on(FLAG_STRUCTURED_ROLES)

# ---- The agent label: the one seam behind DT_FLAG_OPEN_AGENT_LABEL ----------------------------------------------
# Who wrote the piece; it lands as `writer` and `source` as given (provenance only; the store keys nothing on it).
# DT_FLAG_OPEN_AGENT_LABEL (feature flag; on by default; set to 0/false/off for legacy fixed labels), read from the
# environment of the process that runs this client (such as the Gateway Service, which starts `dt post`).
#   off: fixed list, claude-code | codex | pioneer, so every other agent's chat is sent as "pioneer".
#   on:  open: any name of lowercase letters, digits, '-' or '_' (at most 64; "side" reserved for
#        the client's side files); claude-code and codex keep their own folder readers, every other name is the
#        Gateway's spool, read exactly as "pioneer" is. A malformed name is refused before anything is sent.
FLAG_OPEN_AGENT_LABEL = "DT_FLAG_OPEN_AGENT_LABEL"
FIXED_LABELS = ("claude-code", "codex", "pioneer")
FOLDER_HOSTS = ("claude-code", "codex")   # read from their own folders; with the flag on, every other one is a spool
AGENT_LABEL = r"^[a-z0-9][a-z0-9_-]{0,63}$"
RESERVED_LABELS = ("side",)               # the client's own name for side files (hosts.side), never a writer's


def open_agent_label() -> bool:
    """Whether DT_FLAG_OPEN_AGENT_LABEL is on (read on every call; on by default)."""
    return flag_default_on(FLAG_OPEN_AGENT_LABEL)


def agent_label(value: str) -> str:
    """The seam: a writer name as the client takes it. Off: one of today's three. On: any well-formed name."""
    if not open_agent_label():
        if value not in FIXED_LABELS:
            raise ValueError(f"not an agent name: {value!r} (one of {', '.join(FIXED_LABELS)})")
        return value
    if not re.fullmatch(AGENT_LABEL, value) or value in RESERVED_LABELS:
        raise ValueError(f"not an agent name: {value!r} (lowercase letters, digits, '-' or '_', at most 64; "
                         f"not {', '.join(RESERVED_LABELS)})")
    return value


def read_as(host: str) -> str:
    """Which reader a writer's piece is read with: its own; with the flag on, any agent not reading its own folder
    is the Gateway's spool, read as "pioneer" is."""
    return "pioneer" if open_agent_label() and host not in FOLDER_HOSTS else host


Host = Annotated[str, AfterValidator(agent_label)]

@dataclass(frozen=True)
class Asset:
    data: bytes
    kind: str
    mime: str
    marker: str


class Row(BaseModel):
    """One normalized message. The unit the service's intake door counts."""
    seq: int
    role: Role
    kind: str                     # free text from the normalizer
    text: str
    assets: list[Asset] = Field(default_factory=list, exclude=True, repr=False)
    ts: str = ""                  # ISO-8601, or "" when the host recorded none

class Cursor(BaseModel):
    count: int
    hash: str                     # 64 lowercase hex

class Delta(BaseModel):
    """The request body of POST /intake/session."""
    writer: Host
    session: str
    source: str
    title: str = ""
    project: str = ""
    created: str = ""
    is_subagent: bool = False
    kind: str = ""                # conversation, sub-agent, compaction, … (hosts.KINDS)
    parent: str = ""              # the store id of the session it belongs to
    forked_from: str = ""         # the store id an agent says this was forked from (Codex); a cross-check only
    cursor: Cursor
    from_: int = Field(alias="from")
    messages: list[Row]
    after: str

class Accepted(BaseModel):
    session: str; from_: int = Field(alias="from")
    received: int; count: int; hash: str; job: str

class Hit(BaseModel):
    id: str; kind: str; run: str; session: str
    rank: int; seq: int; lo: int; hi: int
    text: str; distance: float; category: str

class Searched(BaseModel):
    question: str; scope: str; k: int
    hits: list[Hit]; excluded_empty: int; ms: int

class Expressed(BaseModel):
    run: str; session: str; n: int
    window: tuple[int, int]; slots: int
    cover: list[dict]; text: str; served_from: str; ms: int


class Stored(BaseModel):
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    kind: str
    mime: str
    byte_len: int
    new: bool
