"""Shared SQLite database for all simba subsystems.

Single database at .simba/simba.db. Each subsystem owns its tables
but shares the connection. Schema is initialized lazily on first connect.
"""

from __future__ import annotations

import contextlib
import dataclasses
import pathlib
import sqlite3
import uuid
from typing import TYPE_CHECKING

import simba._vendor.peewee as pw
import simba.config
import simba.git_roots

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

_SCHEMA_INITIALIZERS: list[Callable[[sqlite3.Connection], None]] = []


@simba.config.configurable("project")
@dataclasses.dataclass
class ProjectConfig:
    """Project identity used to scope facts/memories to one repo.

    ``project_id`` is a stable, opaque token written into the *local*
    ``.simba/config.toml``.  Because that file lives inside the repo, it
    travels with a plain ``mv`` of the folder, so the id survives a move.
    Override it with ``simba config set project.project_id <id>`` (e.g. to
    share an identity across working copies, or after wiping ``.simba/``).
    """

    project_id: str = ""


def register_schema(init_fn: Callable[[sqlite3.Connection], None]) -> None:
    """Register a schema initializer.

    Each subsystem calls this at module level to register its
    ``CREATE TABLE IF NOT EXISTS`` statements. All registered
    initializers run on the first ``get_db()`` call.
    """
    _SCHEMA_INITIALIZERS.append(init_fn)


# ── peewee ORM layer (vendored) ─────────────────────────────────────────────
# Subsystems define peewee Models subclassing ``BaseModel`` and register them
# with ``register_model``.  ``connect(cwd)`` binds the shared deferred database
# to this repo's ``.simba/simba.db`` and ensures all registered tables exist.
# This is the ORM replacement for the raw ``get_db`` / ``register_schema`` path.

database = pw.SqliteDatabase(None, pragmas={"busy_timeout": 3000})


class BaseModel(pw.Model):
    class Meta:
        database = database


_MODELS: list[type[pw.Model]] = []
# path -> len(_MODELS) at the time DDL last ran for that path. Keying on the
# model-set *size* (not just the path) matters because models are registered
# by IMPORTING their module, and some subsystem modules are only imported
# lazily inside route handlers (e.g. simba/memory/usage_events.py, pulled in
# by a handful of simba/memory/routes.py handler bodies, never at module
# level). If connect() ran DDL for a path before such a module was ever
# imported, the model wasn't in _MODELS yet and its table never got created.
# A bare "path seen before" flag then permanently skipped DDL for that path,
# so the late-registered model's table was never created for the rest of the
# process's life. _MODELS only ever grows (register_model dedupes by
# identity), so a plain length comparison is a cheap, correct proxy for "the
# registered model set changed since this path was last verified" -- no new
# DDL runs when nothing changed (cheap on the hot path), but any newly
# registered model invalidates every path's cache entry exactly once.
_schema_ready: dict[str, int] = {}


def register_model(*models: type[pw.Model]) -> None:
    """Register peewee model(s) so ``connect()`` creates their tables."""
    for model in models:
        if model not in _MODELS:
            _MODELS.append(model)


@contextlib.contextmanager
def connect(cwd: pathlib.Path | None = None) -> Generator[pw.SqliteDatabase]:
    """Bind the shared peewee database to ``simba.db`` and yield it.

    Re-entrant via peewee's ``connection_context`` (safe to nest for the same
    repo).  Creates tables for all registered models once per (database path,
    model-set) pair -- so a model registered after this path was already
    marked ready (a lazily-imported subsystem module) still gets its table
    created on the next connect for that path, instead of being silently
    skipped for good.
    """
    path = str(get_db_path(cwd))
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    if database.database != path:
        if not database.is_closed():
            database.close()
        database.init(path)
    with database.connection_context():
        if _schema_ready.get(path) != len(_MODELS):
            # Run legacy raw initializers first (FTS5 virtual tables + triggers
            # that peewee models can't express), then create model tables.
            _init_schemas(database.connection())
            if _MODELS:
                database.create_tables(_MODELS)
            _schema_ready[path] = len(_MODELS)
        yield database


def find_repo_root(cwd: pathlib.Path) -> pathlib.Path | None:
    """Return the Git checkout containing cwd, including linked worktrees."""
    roots = simba.git_roots.resolve(cwd)
    return roots.checkout if roots is not None else None


def find_repository_root(cwd: pathlib.Path) -> pathlib.Path | None:
    """Return the primary checkout that owns shared repository state."""
    roots = simba.git_roots.resolve(cwd)
    return roots.repository if roots is not None else None


def get_db_path(cwd: pathlib.Path | None = None) -> pathlib.Path:
    """Return the path to ``.simba/simba.db``.

    Uses the repository root if one is found, otherwise falls back
    to *cwd* (or ``Path.cwd()``).
    """
    if cwd is None:
        cwd = pathlib.Path.cwd()
    root = find_repository_root(cwd)
    base = root if root is not None else cwd
    return base / ".simba" / "simba.db"


def _init_schemas(conn: sqlite3.Connection) -> None:
    """Run all registered schema initializers."""
    for init_fn in _SCHEMA_INITIALIZERS:
        init_fn(conn)


@contextlib.contextmanager
def get_db(cwd: pathlib.Path | None = None) -> Generator[sqlite3.Connection]:
    """Yield a connection to ``simba.db``, creating schema if needed.

    The connection is closed when the context manager exits.
    """
    db_path = get_db_path(cwd)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        _init_schemas(conn)
        yield conn
    finally:
        conn.close()


def resolve_project_id(cwd: pathlib.Path | None = None) -> str:
    """Return the stable project id for the repo containing *cwd*.

    Reads ``project.project_id`` from config (scoped to the repo root that
    owns the ``.simba/`` DB).  If unset, generates a uuid and persists it to
    the *local* config so it stays stable across folder moves.  Persisting is
    best-effort: a read-only filesystem never breaks fact lookup.
    """
    root = get_db_path(cwd).parent.parent
    cfg = simba.config.load("project", root=root)
    if cfg.project_id:
        return cfg.project_id

    new_id = uuid.uuid4().hex
    with contextlib.suppress(Exception):
        simba.config.set_value(
            "project", "project_id", new_id, scope="local", root=root
        )
    return new_id


def get_connection(cwd: pathlib.Path | None = None) -> sqlite3.Connection | None:
    """Open a connection to ``simba.db`` if the file exists.

    Returns ``None`` when the database file has not been created yet.
    The caller is responsible for closing the connection.
    """
    db_path = get_db_path(cwd)
    if not db_path.exists():
        return None
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    _init_schemas(conn)
    return conn
