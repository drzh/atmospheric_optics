"""Serialize journal writes through one WAL connection in each process."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import sqlite3
from threading import RLock


_lock = RLock()
_connection = None
_identity = None


def _after_fork():
    global _lock, _connection, _identity
    _lock = RLock()
    _connection = None
    _identity = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _file_identity(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return (path, None, None)
    return (path, stat.st_dev, stat.st_ino)


@contextmanager
def journal_transaction(path):
    global _connection, _identity
    path = Path(path).expanduser().resolve()
    with _lock:
        if _connection is None or _identity != _file_identity(path):
            if _connection is not None:
                _connection.close()
                _connection = None
            connection = sqlite3.connect(path, timeout=10, check_same_thread=False)
            try:
                connection.execute("PRAGMA busy_timeout=10000")
                connection.execute("PRAGMA journal_mode=WAL").fetchone()
                _identity = _file_identity(path)
            except (OSError, sqlite3.Error):
                connection.close()
                raise
            _connection = connection
        with _connection:
            yield _connection
