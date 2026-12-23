"""Tests for the agent label behind DT_FLAG_OPEN_AGENT_LABEL (models.agent_label).

On (the default): any well-formed name the Gateway sends is posted as-is and read as its spool.
Off (explicit 0/false/no/off): fixed list, claude-code | codex | pioneer; any other name is refused as argparse refuses it.
"""
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from dt.hosts import _load
from dt.hosts.pioneer import rows
from dt.models import FLAG_OPEN_AGENT_LABEL, Cursor, Delta, agent_label
try:
    from .cursor_support import intakes
except ImportError:
    from cursor_support import intakes

TODAY = ("claude-code", "codex", "pioneer")


@pytest.fixture
def sample_spool(spool):
    return spool(
        [
            {"role": "user", "kind": "message", "text": "Summarize the latest build output.", "ts": "2026-01-15T10:00:00Z"},
            {"role": "assistant", "kind": "response", "text": "All unit checks passed cleanly.", "ts": "2026-01-15T10:00:02Z"},
        ],
        session="sample__2026-01-15-1000",
    )


@pytest.fixture
def flag_on(monkeypatch):
    monkeypatch.delenv(FLAG_OPEN_AGENT_LABEL, raising=False)


@pytest.fixture
def flag_off(monkeypatch):
    monkeypatch.setenv(FLAG_OPEN_AGENT_LABEL, "0")


def _delta(writer):
    return Delta(writer=writer, session="s", source=writer, cursor=Cursor(count=0, hash=""), messages=[], after="",
                 **{"from": 0})


# ---- flag off: default fixed labels, byte for byte -----------------------------------------------------------------

@pytest.mark.parametrize("label", TODAY)
def test_off_takes_todays_three(flag_off, label):
    assert agent_label(label) == label
    assert _delta(label).writer == label


@pytest.mark.parametrize("label", ["antigravity", "opencode", "side", "Antigravity", ""])
def test_off_refuses_every_other_name(flag_off, mock, invoke, capsys, sample_spool, label):
    with pytest.raises(ValueError):
        agent_label(label)
    with pytest.raises(ValidationError):
        _delta(label)
    with pytest.raises(SystemExit) as stop:
        invoke("post", "--host", label, sample_spool)
    assert stop.value.code == 2 and not intakes(mock)
    assert f"argument --host: invalid choice: '{label}' (choose from 'claude-code', 'codex', 'pioneer')" \
        in capsys.readouterr().err


def test_off_the_gateway_spool_is_posted_as_pioneer(flag_off, mock, invoke, sample_spool):
    code, output, err = invoke("post", "--host", "pioneer", sample_spool)
    assert code == 0 and not err and "posted" in output
    body = intakes(mock)[0]["body"]
    assert (body["writer"], body["source"], body["session"]) == ("pioneer", "pioneer", json.loads(sample_spool.read_text())["id"])


# ---- flag on: open ---------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["antigravity", "opencode"])
def test_on_an_agent_is_posted_under_its_own_name_as_a_spool(flag_on, mock, invoke, sample_spool, label):
    code, output, err = invoke("post", "--host", label, sample_spool)
    assert code == 0 and not err and "posted" in output
    body = intakes(mock)[0]["body"]
    spool_data = json.loads(sample_spool.read_text())
    assert (body["writer"], body["source"], body["session"]) == (label, label, spool_data["id"])
    assert body["messages"] == [r.model_dump() for r in rows(sample_spool)]


def test_on_an_agent_reads_exactly_as_pioneer_does(flag_on, sample_spool):
    a_rows, a_env, _ = _load("antigravity", sample_spool)
    p_rows, p_env, _ = _load("pioneer", sample_spool)
    assert a_rows == p_rows
    assert {**a_env, "writer": "pioneer", "source": "pioneer"} == p_env


@pytest.mark.parametrize("label", [*TODAY, "antigravity", "opencode", "agent_2", "a" * 64])
def test_on_well_formed_labels(flag_on, label):
    assert agent_label(label) == label
    assert _delta(label).writer == label


@pytest.mark.parametrize("label", ["", "Antigravity", "bad name", "-x", "a/b", "a" * 65, "side", "née"])
def test_on_malformed_labels_are_refused_before_anything_is_sent(flag_on, mock, invoke, sample_spool, label):
    with pytest.raises(ValueError):
        agent_label(label)
    with pytest.raises(SystemExit) as stop:
        invoke("post", "--host", label, sample_spool)
    assert stop.value.code == 2 and not intakes(mock)


@pytest.mark.parametrize("off_val", ["0", "false", "FALSE", "no", "off", " off "])
def test_explicit_off_values_disable_open_agent_label(monkeypatch, off_val):
    monkeypatch.setenv(FLAG_OPEN_AGENT_LABEL, off_val)
    with pytest.raises(ValueError):
        agent_label("antigravity")


def test_default_unset_enables_open_agent_label(monkeypatch):
    monkeypatch.delenv(FLAG_OPEN_AGENT_LABEL, raising=False)
    assert agent_label("antigravity") == "antigravity"
