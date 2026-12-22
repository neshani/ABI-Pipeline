"""Duplicate a project into an independent copy that shares its sources but not its renders.

A duplicate is how a finished book (or a whole series) is rendered a second time
in another art style: prompts, approvals, characters, timeline state and the
pipeline bookkeeping are copied, while the rendered images are deliberately left
behind.  The copy is a plain project afterwards - no shared state, no version
switching, and nothing elsewhere in the app has to know that it came from a
duplicate.  That is the point: whichever project is open owns its own prompts,
its own cast and its own images, so neither can overwrite the other.

Two rules follow from the images not being copied:

* every copied ``prompts.csv`` starts with ``approved`` cleared, because the
  images those ticks referred to did not come along;
* the copied folder carries no image backups, pack staging or ``illuminations.zip``
  either, since those are dead weight in a project that has not rendered yet.

Order matters.  The folder is copied first, then the project and book rows are
written, and the cast is rebuilt last because ``characters.json`` links
characters to books by *name*, so the rows have to exist before it is read.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Optional

from sqlmodel import Session, select

from database.connection import engine, get_setting
from database.models import Book, Project
from services.prompt_engine import clear_prompt_approvals
from services.sync_engine import (
    ensure_book_chapters_populated,
    heal_project_book_orders,
    sync_book_from_disk,
    sync_project_status,
)

LogFn = Callable[[str], None]

# Rendered artwork is what the duplicate exists to replace.
_IMAGE_SUFFIXES = (".png", ".webp", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
# Archived runs and packaged output would otherwise arrive as dead weight: the
# backup CSVs are rollback leftovers, and a resume checkpoint would make the copy
# look like an unfinished run of its own.
_SKIPPED_FILE_SUFFIXES = (".zip", ".partial.jsonl")
_RESERVED_NAME_CHARS = '\\/:*?"<>|'
# A folder without any of these is not a volume (e.g. ``description_runs/``).
_BOOK_MARKERS = ("metadata.json", "prompts.csv", "transcript.txt")


def _ignore_rendered_assets(directory: str, names: list[str]) -> set[str]:
    """``copytree`` filter: drop images, image backups, pack staging and archives."""
    ignored: set[str] = set()
    for name in names:
        lower = name.lower()
        path = Path(directory) / name
        try:
            is_dir = path.is_dir()
        except OSError:
            is_dir = False

        if is_dir:
            if lower == "images" or lower.startswith("images_backup") or lower.endswith("_pack_staging"):
                ignored.add(name)
            continue

        if lower.endswith(_IMAGE_SUFFIXES) or lower.endswith(_SKIPPED_FILE_SUFFIXES):
            ignored.add(name)
        elif "_backup_" in lower and lower.endswith(".csv"):
            ignored.add(name)
    return ignored


def _rebase_path(value: Optional[str], source_root: Path, target_root: Path) -> Optional[str]:
    """Point a stored path at the copy when it lived inside the source project."""
    if not value:
        return value
    try:
        path = Path(value)
        return str(target_root / path.relative_to(source_root))
    except (ValueError, OSError):
        return value


def validate_new_project_name(source_project_id: int, new_name: str) -> str:
    """Return the cleaned name, or raise ``ValueError`` with a message for the user."""
    with Session(engine) as session:
        source = session.get(Project, source_project_id)
        if not source:
            raise ValueError("Source project not found.")
        output_dir = Path(get_setting("output_dir", "./output", session)).resolve()
        source_name = source.name

        name = (new_name or "").strip()
        if not name:
            raise ValueError("The new project needs a name.")
        if name == source_name:
            raise ValueError("The new project needs a name different from the source.")
        # The output scan and the stale-record pruner both skip these prefixes.
        if name.startswith("_") or name.startswith("."):
            raise ValueError("A project name cannot start with '_' or '.'.")
        if any(char in name for char in _RESERVED_NAME_CHARS):
            raise ValueError("A project name cannot contain path separators or reserved characters.")
        if (output_dir / name).exists():
            raise ValueError(f"A folder named '{name}' already exists in the output directory.")
        if session.exec(select(Project).where(Project.name == name)).first():
            raise ValueError(f"A project named '{name}' already exists.")
        return name


def _rewrite_metadata_project_name(root: Path, project_name: str) -> None:
    """Point every copied ``metadata.json`` at the new project."""
    for meta_path in root.rglob("metadata.json"):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or data.get("project_name") == project_name:
            continue
        data["project_name"] = project_name
        try:
            meta_path.write_text(json.dumps(data, indent=4), encoding="utf-8")
        except Exception:
            pass


def duplicate_project(
    source_project_id: int,
    new_name: str,
    log: Optional[LogFn] = None,
) -> dict:
    """Fork a project folder and its database records, leaving every image behind.

    Returns a summary dict for the caller's notification.  Raises ``ValueError``
    for anything the user can fix (bad or taken name) and lets unexpected errors
    propagate after cleaning up the half-built copy.
    """
    def say(message: str) -> None:
        if log:
            log(f"[Duplicate-Engine] {message}")

    name = validate_new_project_name(source_project_id, new_name)

    with Session(engine) as session:
        source = session.get(Project, source_project_id)
        output_dir = Path(get_setting("output_dir", "./output", session)).resolve()
        is_batch = bool(source.is_batch)
        source_name = source.name
        # Plain dicts: the session is closed before the (possibly slow) file copy.
        specs = [
            {
                "name": book.name,
                "path": book.path,
                "cover_path": book.cover_path,
                "author": book.author,
                "display_title": book.display_title,
                "is_side_story": bool(book.is_side_story),
                "book_order": book.book_order,
                "duration": book.duration,
            }
            for book in session.exec(select(Book).where(Book.project_id == source_project_id)).all()
        ]

    source_dir = output_dir / source_name
    if not source_dir.is_dir():
        raise ValueError(f"The source project folder is missing: {source_dir}")
    target_dir = output_dir / name

    say(f"Copying '{source_dir.name}' to '{target_dir.name}' (images and archives excluded)...")
    try:
        shutil.copytree(source_dir, target_dir, ignore=_ignore_rendered_assets)
        _rewrite_metadata_project_name(target_dir, name)

        approvals_cleared = 0
        for csv_path in target_dir.rglob("*.csv"):
            approvals_cleared += clear_prompt_approvals(csv_path)
        say(f"Cleared {approvals_cleared} approval(s) that referred to images not copied.")
    except Exception:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    new_project_id = None
    books_created = 0
    try:
        with Session(engine) as session:
            project = Project(
                name=name,
                path=str(target_dir.resolve()),
                status="Imported",
                is_batch=is_batch,
            )
            session.add(project)
            session.commit()
            session.refresh(project)
            new_project_id = project.id

            covered: set[str] = set()
            for spec in specs:
                book_dir = target_dir / spec["name"]
                if not book_dir.is_dir():
                    say(f"Warning: copied folder for '{spec['name']}' is missing; skipped.")
                    continue
                covered.add(spec["name"])

                book = Book(
                    project_id=project.id,
                    name=spec["name"],
                    path=_rebase_path(spec["path"], source_dir, target_dir) or str(book_dir.resolve()),
                    cover_path=_rebase_path(spec["cover_path"], source_dir, target_dir),
                    author=spec["author"],
                    display_title=spec["display_title"],
                    is_side_story=spec["is_side_story"],
                    # The source's order is the intended reading order (a prequel
                    # sorts by it, not by name); carry it rather than re-deriving.
                    book_order=spec["book_order"],
                    duration=spec["duration"],
                    status="Imported",
                    progress=0.0,
                )
                session.add(book)
                session.commit()
                session.refresh(book)

                ensure_book_chapters_populated(book, book_dir, book.path, session)
                # Recomputes word counts, image tallies, status and progress from
                # the copied files - so the duplicate reports no images rendered.
                sync_book_from_disk(book.id, session)
                session.commit()
                books_created += 1

            # Anything on disk the source database did not know about still belongs
            # in the copy; the audit would otherwise add it later as a surprise.
            # Only folders that look like a volume are registered - a project folder
            # also holds things like ``description_runs/``, which is not a book.
            for book_dir in sorted(target_dir.iterdir()):
                if not book_dir.is_dir() or book_dir.name.startswith((".", "_")):
                    continue
                if book_dir.name in covered:
                    continue
                if not any((book_dir / marker).exists() for marker in _BOOK_MARKERS):
                    continue
                book = Book(
                    project_id=project.id,
                    name=book_dir.name,
                    path=str(book_dir.resolve()),
                    status="Imported",
                    progress=0.0,
                )
                session.add(book)
                session.commit()
                session.refresh(book)
                ensure_book_chapters_populated(book, book_dir, book.path, session)
                sync_book_from_disk(book.id, session)
                session.commit()
                books_created += 1

            heal_project_book_orders(project.id, session)
            sync_project_status(project.id, session)
            session.commit()
    except Exception:
        # Leave neither a half-built folder nor orphan DB rows behind: a folder the
        # database does not know about would be ingested by the next output scan.
        if new_project_id is not None:
            with Session(engine) as session:
                project = session.get(Project, new_project_id)
                if project:
                    for book in session.exec(select(Book).where(Book.project_id == new_project_id)).all():
                        session.delete(book)
                    session.delete(project)
                    session.commit()
        shutil.rmtree(target_dir, ignore_errors=True)
        raise

    # Rebuilt from characters.json, which the folder copy brought along. This runs
    # after the book rows exist because the file links characters to books by name.
    cast_warning = None
    try:
        from services.character_manager import sync_project_characters_from_json
        sync_project_characters_from_json(new_project_id)
    except Exception as exc:
        cast_warning = str(exc)
        say(f"Warning: the cast could not be rebuilt from characters.json: {exc}")

    say(f"Created project '{name}' with {books_created} volume(s).")
    return {
        "project_id": new_project_id,
        "name": name,
        "books": books_created,
        "approvals_cleared": approvals_cleared,
        "cast_warning": cast_warning,
    }
