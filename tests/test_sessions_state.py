"""Unit tests for session-lifecycle helpers (review findings W1/W2):
SessionStore idle reaping, conversion-timeout reaping, listing accessor."""
from __future__ import annotations

import time

import pytest

from app.errors import SessionLimit
from app.state import Session, SessionStore


def _mk(i: int, status: str = "ready") -> Session:
    s = Session(f"sid{i}", f"f{i}.mzXML", "folder", "/tmp/f.mzXML")
    s.status = status
    s.masses = [1.0, 2.0, 3.0]  # sentinel: reaping must drop the reference
    return s


def _put(store: SessionStore, *sessions: Session) -> None:
    for s in sessions:
        store._sessions[s.id] = s


def test_reap_removes_idle_keeps_recent():
    store = SessionStore(max_active_sessions=8)
    old, fresh = _mk(1), _mk(2)
    _put(store, old, fresh)
    old.last_access = time.time() - 10_000
    reaped = store.reap_idle(ttl_s=3600, convert_timeout_s=3600)
    assert [s.id for s in reaped] == [old.id]
    assert len(store) == 1
    assert old.masses is None and fresh.masses == [1.0, 2.0, 3.0]


def test_reap_converting_within_timeout_kept():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1, status="converting")
    s.convert_started_at = time.time() - 60
    _put(store, s)
    reaped = store.reap_idle(ttl_s=60, convert_timeout_s=3600)
    assert reaped == [] and len(store) == 1 and s.status == "converting"


def test_reap_converting_beyond_timeout_dropped_and_marked():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1, status="converting")
    s.convert_started_at = time.time() - 10_000
    _put(store, s)
    reaped = store.reap_idle(ttl_s=3600, convert_timeout_s=3600)
    assert [x.id for x in reaped] == [s.id]
    assert len(store) == 0
    assert s.status == "error" and "timed out" in (s.convert_error or "")


def test_all_and_summary_last_access():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1)
    _put(store, s)
    assert store.all() == [s]
    summ = s.summary()
    assert summ["session_id"] == s.id and "last_access" in summ


def test_session_limit_message_mentions_reclaim():
    store = SessionStore(max_active_sessions=1)
    _put(store, _mk(1))
    with pytest.raises(SessionLimit) as ei:
        store.create("f2.mzXML", "folder", "/tmp/f2.mzXML")
    msg = str(ei.value)
    assert "SESSION_TTL_MIN" in msg and "reclaimed" in msg


# ── hidden-grace reaping (forgotten background tabs must free slots) ──

def test_mark_visibility_semantics():
    s = Session("sidX", "f.mzXML", "folder", "/tmp/f.mzXML")
    assert s.hidden_since is None
    s.mark_visibility(True)
    h1 = s.hidden_since
    assert h1 is not None
    s.mark_visibility(True)
    assert s.hidden_since == h1          # период не сбрасывается
    s.mark_visibility(False)
    assert s.hidden_since is None        # видимый пинг обнуляет счётчик


def test_reap_hidden_beyond_grace():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1)
    s.last_access = time.time()          # свежий — TTL бы не поймал
    s.hidden_since = time.time() - 10_000
    _put(store, s)
    reaped = store.reap_idle(ttl_s=3600, convert_timeout_s=3600, hidden_grace_s=3600)
    assert [x.id for x in reaped] == [s.id]
    assert len(store) == 0


def test_reap_hidden_within_grace_kept():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1)
    s.last_access = time.time()
    s.hidden_since = time.time() - 60
    _put(store, s)
    reaped = store.reap_idle(ttl_s=3600, convert_timeout_s=3600, hidden_grace_s=3600)
    assert reaped == [] and len(store) == 1


def test_reap_hidden_policy_disabled_without_arg():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1)
    s.last_access = time.time()
    s.hidden_since = time.time() - 10_000
    _put(store, s)
    reaped = store.reap_idle(ttl_s=3600, convert_timeout_s=3600)
    assert reaped == [] and len(store) == 1


def test_summary_exposes_hidden_s():
    store = SessionStore(max_active_sessions=8)
    s = _mk(1)
    _put(store, s)
    assert s.summary()["hidden_s"] is None
    s.hidden_since = time.time() - 120
    assert 100 < s.summary()["hidden_s"] < 200
