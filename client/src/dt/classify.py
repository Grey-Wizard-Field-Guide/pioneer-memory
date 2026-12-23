"""Strict full-envelope classification of unmarked non-human user-channel rows.

Implements the shared Gateway and Memory structured-role classification rules:
- Pioneer agent-to-agent mail envelope -> `("mail", "mail")`
- Balanced `<task-notification>...</task-notification>` blocks -> `("system", "task_notification")`
- Strict CLI/harness wrapper blocks (`<local-command-stdout>`, `<local-command-stderr>`,
  `<command-message>`, `<system-reminder>`, `<fork-boilerplate>`, `[WarnNearLimits]`) -> `("system", "system_notice")`
- Everything else (including `[Request interrupted by user]`, `<image>`, `[image1]`,
  `<send_user_message_question_reply>`, `<pasted_content>`, and human prose quoting mail or
  XML tags) stays `("user", "message")`.
"""
from __future__ import annotations

import re

_MAIL_HEAD_RE = re.compile(r"^Mail for [^\n]+, from [^\n]+\n\n")
_HEADER_LINE_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]*:[ \t]*.*$")
_FROM_LINE_RE = re.compile(r"^from:[ \t]*", re.IGNORECASE)
_TO_LINE_RE = re.compile(r"^to:[ \t]*", re.IGNORECASE)
_FILE_FOOTER_RE = re.compile(r"\n\nFile: /[^\n]+")
_MAILBOX_TRAILER_RE = re.compile(r"^\n\nYou hold the mailbox `[^`\n]+`: [^\n]+$")

_SYSTEM_NOTICE_TAGS = (
    "local-command-stdout",
    "local-command-stderr",
    "command-message",
    "system-reminder",
    "fork-boilerplate",
)
_WARN_NEAR_LIMITS_SINGLE_RE = re.compile(r"^\[(?:WarnNearLimits|LimitWarner)(?:[: \t][^\n\]]*)?\]$")


def _is_warn_near_limits(text: str) -> bool:
    """True iff trimmed `text` is a `[WarnNearLimits]` / `[LimitWarner]` harness prompt.

    Matches both bare markers (`[WarnNearLimits]`, `[LimitWarner]`) and real multi-line
    `pydantic_ai_harness` payloads whose first line is `[WarnNearLimits]` or `[LimitWarner]`
    and whose second line begins with `URGENT: ` or `CRITICAL: `. Rejects surrounding human prose.
    """
    s = text.replace("\r\n", "\n").strip()
    if not s:
        return False
    if "\n" not in s:
        return bool(_WARN_NEAR_LIMITS_SINGLE_RE.match(s))
    first, rest = s.split("\n", 1)
    if first.strip() not in ("[WarnNearLimits]", "[LimitWarner]"):
        return False
    second = rest.lstrip("\n").split("\n", 1)[0]
    return second.startswith("URGENT: ") or second.startswith("CRITICAL: ")


def _is_strict_mail_envelope(text: str) -> bool:
    """True iff `text` is an exact Gateway-delivered Pioneer mail card with no leading/trailing human prose."""
    s = text.replace("\r\n", "\n").rstrip("\n")
    m = _MAIL_HEAD_RE.match(s)
    if not m:
        return False
    rest = s[m.end():]
    sep = rest.find("\n\n")
    if sep == -1:
        return False
    hdr_block = rest[:sep]
    hdr_lines = hdr_block.split("\n")
    if not hdr_lines or not _FROM_LINE_RE.match(hdr_lines[0]):
        return False
    if not all(_HEADER_LINE_RE.match(ln) for ln in hdr_lines):
        return False
    if not any(_TO_LINE_RE.match(ln) for ln in hdr_lines):
        return False
    tail_region = rest[sep:]
    last_file = None
    for fm in _FILE_FOOTER_RE.finditer(tail_region):
        last_file = fm
    if last_file is None:
        return False
    after_file = tail_region[last_file.end():]
    if after_file == "":
        return True
    return bool(_MAILBOX_TRAILER_RE.match(after_file))


def _consume_balanced_tag(s: str, pos: int, tag: str) -> int | None:
    """If `s[pos:]` starts with `<tag>` or `<tag ...>`, return the index just after its matching `</tag>`."""
    open_prefix = f"<{tag}"
    if not s.startswith(open_prefix, pos):
        return None
    after_name = pos + len(open_prefix)
    if after_name >= len(s):
        return None
    nxt = s[after_name]
    if nxt == ">":
        cursor = after_name + 1
    elif nxt in (" ", "\t", "\n"):
        gt = s.find(">", after_name)
        if gt == -1:
            return None
        cursor = gt + 1
    else:
        return None

    close_tok = f"</{tag}>"
    depth = 1
    while depth > 0:
        next_close = s.find(close_tok, cursor)
        if next_close == -1:
            return None
        next_open = s.find(open_prefix, cursor)
        if next_open != -1 and next_open < next_close:
            an = next_open + len(open_prefix)
            if an < len(s) and s[an] in (">", " ", "\t", "\n"):
                gt = s.find(">", an)
                if gt != -1 and gt < next_close:
                    depth += 1
                    cursor = gt + 1
                    continue
        depth -= 1
        cursor = next_close + len(close_tok)
    return cursor


def _is_only_balanced_blocks(text: str, tags: tuple[str, ...]) -> bool:
    """True iff trimmed `text` is 1+ balanced blocks from `tags` with only whitespace between."""
    s = text.replace("\r\n", "\n").strip()
    if not s:
        return False
    pos, n, count = 0, len(s), 0
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        advanced = None
        for tag in tags:
            end = _consume_balanced_tag(s, pos, tag)
            if end is not None:
                advanced = end
                break
        if advanced is None:
            return False
        pos = advanced
        count += 1
    return count > 0


def classify_unmarked_user_text(text: str) -> tuple[str, str]:
    """Classify an unmarked user-channel text payload into `(role, kind)`.

    Defaults strictly to `("user", "message")` on any ambiguity or surrounding human prose.
    """
    if not text:
        return ("user", "message")
    if _is_strict_mail_envelope(text):
        return ("mail", "mail")
    if _is_only_balanced_blocks(text, ("task-notification",)):
        return ("system", "task_notification")
    if _is_warn_near_limits(text) or _is_only_balanced_blocks(text, _SYSTEM_NOTICE_TAGS):
        return ("system", "system_notice")
    return ("user", "message")
