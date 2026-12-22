"""Idempotent schema migrations for existing user databases.

The project's Files-as-Source-of-Truth pattern heals *data*: delete
``abi_pipeline.db`` and it re-syncs from ``output/``. It does **not** heal
*schema*. A user upgrading the app keeps their existing database, and
``SQLModel.metadata.create_all()`` only creates tables that are missing -- it
never renames a column that already exists. So every column rename gets an
entry here, and every entry must be safe to run on every startup.

This module is the one place that knows about retired column names and columns
added after a table first shipped. Anything that reads *files* written before a
rename is handled separately by ``services/compat.py``.

Vocabulary (do not blur these):
    shot  -- the image unit. One chunk of text renders to one image. -> shot_num
    scene -- the narrative unit. One or more shots belong to a scene. -> scene_num

Retired names:
    scene_num (on sceneprompt, charactertimelineevent) -> shot_num
        Historic naming called the image unit a "scene". It is a shot.
"""

import os
import sqlite3
import time

from sqlalchemy.exc import SQLAlchemyError

# (table, retired_column, current_column)
COLUMN_RENAMES = [
    ("sceneprompt", "scene_num", "shot_num"),
    ("charactertimelineevent", "scene_num", "shot_num"),
]

# Retired index NAMES. When SQLite renames a column it rewrites the SQL of any
# index that covers it but leaves the index's own name alone, so a database can
# end up with ``ix_..._scene_num`` pointing at ``shot_num``. Cosmetic, but a
# stale name in the schema is exactly what misleads a reader later.
# The stored SQL is reused verbatim with only the name substituted.
INDEX_RENAMES = [
    ("ix_sceneprompt_scene_num", "ix_sceneprompt_shot_num"),
    ("ix_charactertimelineevent_scene_num", "ix_charactertimelineevent_shot_num"),
]


# (table, column, SQL type) added when missing. SQLite's ADD COLUMN is instant
# and lossless; it is how a database upgraded from an older build gains a field
# without a rebuild. A column is never dropped here: old values stay readable.
COLUMN_ADDS = [
    ("charactertimelineevent", "sex", "TEXT"),
    ("charactertimelineevent", "species", "TEXT"),
    ("charactertimelineevent", "age", "TEXT"),
    ("charactertimelineevent", "hair_color", "TEXT"),
    ("charactertimelineevent", "hair_style", "TEXT"),
    ("charactertimelineevent", "eye_color", "TEXT"),
    ("charactertimelineevent", "face", "TEXT"),
    ("charactertimelineevent", "build", "TEXT"),
    ("charactertimelineevent", "attire", "TEXT"),
    ("charactertimelineevent", "carried", "TEXT"),
    ("charactertimelineevent", "notes", "TEXT"),
    ("charactertimelineevent", "source", "TEXT"),
    ("character", "pinned_traits", "TEXT"),
    ("book", "is_side_story", "BOOLEAN DEFAULT 0"),
    ("book", "book_order", "INTEGER"),
    ("book", "author", "TEXT"),
    ("book", "display_title", "TEXT"),
]


def _table_exists(conn, table: str) -> bool:
    row = conn.exec_driver_sql(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def _columns(conn, table: str) -> set:
    rows = conn.exec_driver_sql(f'PRAGMA table_info("{table}")').fetchall()
    return {r[1] for r in rows}


def _add_columns(conn) -> list:
    """Add missing columns, leaving existing data untouched."""
    applied = []
    for table, column, sql_type in COLUMN_ADDS:
        if not _table_exists(conn, table):
            continue
        if column in _columns(conn, table):
            continue
        conn.exec_driver_sql(
            f'ALTER TABLE "{table}" ADD COLUMN "{column}" {sql_type}')
        applied.append(f"{table}.{column} added")
    return applied


def _rename_indexes(conn) -> list:
    """Recreate retired index names, reusing their stored SQL verbatim."""
    applied = []
    for old, new in INDEX_RENAMES:
        row = conn.exec_driver_sql(
            "SELECT sql FROM sqlite_master WHERE type='index' AND name = ?", (old,)
        ).fetchone()
        if not row or not row[0]:
            continue
        if conn.exec_driver_sql(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name = ?", (new,)
        ).fetchone():
            continue
        conn.exec_driver_sql(f'DROP INDEX "{old}"')
        conn.exec_driver_sql(row[0].replace(old, new, 1))
        applied.append(f"index {old} -> {new}")
    return applied


def pending_changes(engine) -> list:
    """Changes ``apply_migrations`` would make right now, without modifying the DB."""
    changes = []
    try:
        with engine.connect() as conn:
            for table, retired, current in COLUMN_RENAMES:
                if not _table_exists(conn, table):
                    continue
                cols = _columns(conn, table)
                if retired in cols and current not in cols:
                    changes.append(f"{table}.{retired} -> {current}")
            for table, column, _sql_type in COLUMN_ADDS:
                if not _table_exists(conn, table):
                    continue
                if column not in _columns(conn, table):
                    changes.append(f"{table}.{column} added")
            for old, new in INDEX_RENAMES:
                row = conn.exec_driver_sql(
                    "SELECT 1 FROM sqlite_master WHERE type='index' AND name = ?", (old,)
                ).fetchone()
                if not row:
                    continue
                if not conn.exec_driver_sql(
                    "SELECT 1 FROM sqlite_master WHERE type='index' AND name = ?", (new,)
                ).fetchone():
                    changes.append(f"index {old} -> {new}")
    except SQLAlchemyError:
        return []
    return changes


def backup_database(db_file) -> str:
    """Write a consistent copy beside ``db_file`` before schema migrations.

    Named like the repo's manual backups (``abi_pipeline.db.pre_migration_<ts>``)
    and covered by the ``abi_pipeline.db.pre_*`` gitignore rule. Uses SQLite's
    online backup API so the copy is consistent even if journal mode is WAL.
    Returns the backup path, or ``""`` when there is no database file.
    """
    src = os.fspath(db_file)
    if not os.path.exists(src):
        return ""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    dest = f"{src}.pre_migration_{stamp}"
    suffix = 2
    while os.path.exists(dest):
        dest = f"{src}.pre_migration_{stamp}_{suffix}"
        suffix += 1
    source = sqlite3.connect(src)
    try:
        target = sqlite3.connect(dest)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()
    return dest


def apply_migrations(engine) -> list:
    """Add missing columns and rename retired ones. Returns a list of changes.

    Safe to call on every startup:
      * a fresh database already has the current schema, so nothing matches;
      * an already-migrated database has no retired column and every new column
        present, so nothing matches;
      * a half-migrated table (both columns present) is left alone rather than
        guessed at.

    A failure here must never prevent the app from starting -- callers treat the
    return value as informational and the caller wraps this in try/except.
    """
    applied = []
    try:
        with engine.begin() as conn:
            for table, retired, current in COLUMN_RENAMES:
                if not _table_exists(conn, table):
                    continue
                cols = _columns(conn, table)
                if retired not in cols or current in cols:
                    continue
                conn.exec_driver_sql(
                    f'ALTER TABLE "{table}" RENAME COLUMN "{retired}" TO "{current}"'
                )
                applied.append(f"{table}.{retired} -> {current}")
            applied.extend(_add_columns(conn))
            applied.extend(_rename_indexes(conn))
    except SQLAlchemyError as exc:  # pragma: no cover - defensive
        print(f"[Migrations] column rename failed, continuing: {exc}")
    return applied
