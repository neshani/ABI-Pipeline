"""Shot-role prompt library.

Prompts are plain-text files under ``./prompt_templates/shot_roles``:

    shared.txt             common block; contains a ``<role>`` marker
    shot_direction.txt     the Shot Planner prompt (standalone, variant-capable)
    single.txt             role fragment - used when the Shot Planner is off
    wide.txt               role fragment
    wide_with_figures.txt  a variant of ``wide``
    character.txt          role fragment
    insert.txt             role fragment

A role's effective prompt is ``shared.txt`` with its ``<role>`` marker replaced
by the chosen variant fragment, so the role rules always land ahead of the
``PASSAGE:`` block. ``<text>`` is substituted with the passage at run time.

The Shot Planner is not spliced: it is read standalone by ``shot_planner`` and
selected from its own active variant, like the roles.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from database.connection import get_setting, set_setting
from services.prompt_defaults import DEFAULT_PROMPTS

LIB_DIR = Path("./prompt_templates/shot_roles")
_SHARED = "shared.txt"

# The Shot Planner prompt is a standalone slot: it is not spliced into the
# shared block and takes no ``<text>`` marker. Its file stem doubles as its
# variant-slot name, so it uses the same variant machinery as the roles.
PLANNER_SLOT = "shot_direction"

# Shot types the planner may return. NONE is no longer offered to the planner;
# it survives only as the internal sentinel for an unparsed or unanswered line
# (kept so a dead LLM still degrades to the single prompt instead of a guess).
SHOT_TYPES = ("WIDE", "CHARACTER", "INSERT", "NONE")

# Roles that have a prompt fragment. "single" is the planner-off fallback.
SHOT_ROLES = ("single", "wide", "character", "insert")

# Where a role goes when it declines to answer. The INSERT fragment refuses when
# the passage holds nothing worth showing close, and the step out of a refusal is
# always outward - to the place, then to the unconstrained prompt. Never to
# CHARACTER: demanding a person from a passage that has none is exactly the
# invented-subject failure the shared block forbids ("Physically Present
# Characters Only"), and the model satisfies it by making somebody up.
FALLBACK_ROLES: Dict[str, Tuple[str, ...]] = {
    "insert": ("wide", "single"),
    "character": ("wide", "single"),
    "wide": ("single",),
    "single": (),
}


def fallback_roles(role: str) -> Tuple[str, ...]:
    """Roles to try, in order, when ``role`` returns no usable prompt."""
    return FALLBACK_ROLES.get(role, ())


# Slots the editor shows and the run-time snapshot records: the common block,
# the standalone Shot Planner, then the role fragments.
EDIT_SLOTS = ("shared", PLANNER_SLOT) + SHOT_ROLES

# Planner modes: "auto" uses the planner's shot type; a role name forces one;
# "off" sends everything through the single prompt.
SHOT_MODES = ("auto", "wide", "character", "insert", "off")

_SETTING_ACTIVE = "shot_role_variant_{role}"  # one active variant per role
_SETTING_MODE = "shot_mode_default"           # project-level default mode

_SHOT_TO_ROLE = {"WIDE": "wide", "CHARACTER": "character", "INSERT": "insert"}


def lib_dir() -> Path:
    ensure_default_prompts()
    return LIB_DIR


def ensure_default_prompts() -> List[str]:
    """Write missing base slot files from code defaults. Never overwrites.

    ``prompt_templates/`` is user-owned and gitignored, so neither a fresh
    clone nor an upgraded user has these files on disk. Seeding on demand keeps
    the library complete without ever touching a prompt the user has edited.
    """
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    created: List[str] = []
    for slot, text in DEFAULT_PROMPTS.items():
        path = LIB_DIR / f"{slot}.txt"
        if not path.exists():
            path.write_text(text, encoding="utf-8")
            created.append(slot)
    return created


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def shared_text(variant: Optional[str] = None) -> str:
    """The shared block, using the active shared variant unless one is named."""
    return read_variant("shared", variant or get_active_variant("shared"))


def shot_direction_text() -> str:
    """The active Shot Planner prompt (its own variant slot, no ``<role>``)."""
    return read_variant(PLANNER_SLOT, get_active_variant(PLANNER_SLOT))


def planner_text(selection: Optional[Dict[str, str]] = None) -> str:
    """The Shot Planner prompt for a captured selection, else the active one."""
    if selection is None:
        return shot_direction_text()
    return read_variant(PLANNER_SLOT, selection.get(PLANNER_SLOT, PLANNER_SLOT))


def list_variants(role: str) -> List[str]:
    """Variant stems for a role: ``<role>.txt`` plus ``<role>_*.txt``.

    The base variant (``<role>``) is always present and always first.
    """
    ensure_default_prompts()
    stems = {p.stem for p in LIB_DIR.glob(f"{role}*.txt")
             if p.stem == role or p.stem.startswith(role + "_")}
    stems.add(role)
    return [role] + sorted(stems - {role})


def read_variant(role: str, variant: Optional[str] = None) -> str:
    """Read a variant file, seeding the base slots first.

    A missing variant is an error rather than an empty string: an empty
    ``shared`` block or role fragment silently sends a blank (or malformed)
    prompt to the model, which looks like bad generations instead of a missing
    file.
    """
    ensure_default_prompts()
    stem = variant or role
    path = LIB_DIR / f"{stem}.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Prompt file missing: {path}. "
            f"Select the base variant '{role}' or create '{stem}' in Prompt Lab.")
    return _read(path)


def get_active_variant(role: str) -> str:
    """Active variant stem for a role; defaults to the base variant.

    A stored setting can outlive the file it names (a variant was deleted, or
    the setting came from another machine). Fall back to the base slot rather
    than failing every prompt generation with a missing-file error.
    """
    variant = get_setting(_SETTING_ACTIVE.format(role=role), role)
    if variant not in list_variants(role):
        return role
    return variant


def set_active_variant(role: str, variant: str) -> None:
    set_setting(_SETTING_ACTIVE.format(role=role), variant)


def assemble(shared: str, fragment: str) -> str:
    """Splice a role fragment into the shared block at its ``<role>`` marker.

    Falls back to plain concatenation when the marker is absent, and to the
    bare fragment when the shared block is empty.
    """
    fragment = fragment.strip("\n")
    if not shared:
        return fragment
    if "<role>" in shared:
        return shared.replace("<role>", fragment)
    return shared.rstrip("\n") + "\n" + fragment + "\n"


def compose(role: str, variant: Optional[str] = None) -> str:
    """``shared.txt`` with ``<role>`` replaced by the active role fragment."""
    return assemble(shared_text(), read_variant(role, variant))


def render(role: str, passage: str, variant: Optional[str] = None) -> str:
    """The exact string sent to the LLM for one passage."""
    return neutralise(compose(role, variant).replace("<text>", passage))


def render_from(shared: str, fragment: str, passage: str) -> str:
    """Compose from explicit text.

    Used by the editor so unsaved drafts can be tested without being saved,
    which is the sandbox behaviour the old playground had.
    """
    return neutralise(assemble(shared, fragment).replace("<text>", passage))


def neutralise(text: str) -> str:
    """Resolve markers a caller had no value for, so a preview never shows one.

    ``<focus>`` and ``<place_rules>`` are filled by ``render_with_selection``
    when a plan exists. A preview or a test bench has no plan, and a literal
    ``<place_rules>`` in the prompt is worse than no setting line at all.
    """
    return (text.replace("<place_rules>", "")
                .replace("<focus>", _FOCUS_FALLBACK))


def variant_stem(slot: str, name: str) -> str:
    """Turn a user-entered variant name into a file stem for ``slot``."""
    name = name.strip().replace(" ", "_")
    return name if name.startswith(slot) else f"{slot}_{name}"


def save_variant(slot: str, variant: str, text: str) -> Path:
    """Write a variant file for a slot (creating it if new)."""
    LIB_DIR.mkdir(parents=True, exist_ok=True)
    path = LIB_DIR / f"{variant}.txt"
    path.write_text(text, encoding="utf-8")
    return path


def delete_variant(slot: str, variant: str) -> bool:
    """Delete a variant. The base variant (``<slot>.txt``) is never deleted."""
    if variant == slot:
        return False
    path = LIB_DIR / f"{variant}.txt"
    if path.exists():
        path.unlink()
        return True
    return False


def resolve_role(shot_type: Optional[str], mode: str) -> Optional[str]:
    """Role to use for a scene, or ``None`` when the scene is skipped.

    ``mode`` is ``"auto"`` (use the planner's shot type), a forced role
    (``"wide"`` / ``"character"`` / ``"insert"``), or ``"off"`` (the single
    prompt for every chunk).
    """
    if mode == "off":
        return "single"
    if mode in ("wide", "character", "insert"):
        return mode
    shot = (shot_type or "").upper()
    if shot == "NONE":
        return None
    return _SHOT_TO_ROLE.get(shot, "single")


# --- shot mode: per book, with a project-level default ---------------------

def mode_marker_path(project_name: str, book_name: str) -> Path:
    base = Path(get_setting("output_dir", "./output")).resolve()
    return base / project_name / book_name / ".shot_mode"


def get_default_shot_mode() -> str:
    """Project-wide default shot mode."""
    mode = get_setting(_SETTING_MODE, "auto")
    return mode if mode in SHOT_MODES else "auto"


def set_default_shot_mode(mode: str) -> None:
    if mode not in SHOT_MODES:
        raise ValueError(f"unknown shot mode: {mode!r}")
    set_setting(_SETTING_MODE, mode)


def get_shot_mode_override(project_name: str, book_name: str) -> Optional[str]:
    """The per-book override, or ``None`` when the book inherits the default."""
    marker = mode_marker_path(project_name, book_name)
    if marker.exists():
        value = marker.read_text(encoding="utf-8").strip().lower()
        if value in SHOT_MODES:
            return value
    return None


def get_shot_mode(project_name: str, book_name: str) -> str:
    """Per-book mode from a ``.shot_mode`` marker, else the project default."""
    return get_shot_mode_override(project_name, book_name) or get_default_shot_mode()


def set_shot_mode(project_name: str, book_name: str, mode: str) -> None:
    """Write the per-book mode marker (mirrors ``.transcript_approved``)."""
    if mode not in SHOT_MODES:
        raise ValueError(f"unknown shot mode: {mode!r}")
    marker = mode_marker_path(project_name, book_name)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(mode, encoding="utf-8")


def clear_shot_mode(project_name: str, book_name: str) -> None:
    """Drop a per-book override so the book inherits the project default."""
    marker = mode_marker_path(project_name, book_name)
    if marker.exists():
        marker.unlink()


# --- per-book variant pins -------------------------------------------------

# A volume may pin its own variant for any slot: a first-person narrator that
# only one book has, or a house style that does not belong to the others. The
# global setting stays the project-wide default; this file is the exception. It
# lives beside the book's other per-book markers (``.shot_mode``) rather than in
# the database, because it describes this one transcript's prose.
VARIANTS_FILENAME = "prompt_variants.json"


def variants_path(project_name: str, book_name: str) -> Path:
    base = Path(get_setting("output_dir", "./output")).resolve()
    return base / project_name / book_name / VARIANTS_FILENAME


def get_book_variants(project_name: str, book_name: str) -> Dict[str, str]:
    """``{slot: variant}`` pinned for this book; empty when it inherits.

    An unknown slot or a variant that does not exist is ignored rather than
    raised. ``read_variant`` returns "" for a missing file, so a typo would
    otherwise produce a prompt with no role fragment at all - a shared block
    with no shot rules - and nothing would say why. This is the only place that
    mistake can be caught before it reaches the model.
    """
    path = variants_path(project_name, book_name)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    pinned: Dict[str, str] = {}
    for slot, variant in data.items():
        variant = str(variant or "").strip()
        if slot in EDIT_SLOTS and variant in list_variants(slot):
            pinned[slot] = variant
    return pinned


def set_book_variants(project_name: str, book_name: str,
                      variants: Dict[str, str]) -> Path:
    """Pin variants for one book. An empty mapping drops the file."""
    path = variants_path(project_name, book_name)
    pinned = {slot: str(v).strip() for slot, v in variants.items()
              if slot in EDIT_SLOTS and str(v).strip() in list_variants(slot)}
    if not pinned:
        if path.exists():
            path.unlink()
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pinned, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


# --- run-time selection snapshot -------------------------------------------

def active_selection(project_name: Optional[str] = None,
                     book_name: Optional[str] = None) -> Dict[str, str]:
    """Snapshot of the active variant for every slot.

    Taken once at the start of a book's run so a variant change made mid-run
    cannot split that book between two prompt versions. Nothing is persisted -
    the next run picks up whatever is active then.

    A book's own ``prompt_variants.json`` overrides the global choice for the
    slots it pins, so a prompt written for one book's prose belongs to that book
    instead of to every book until someone remembers to switch it back.
    """
    selection = {slot: get_active_variant(slot) for slot in EDIT_SLOTS}
    if project_name and book_name:
        selection.update(get_book_variants(project_name, book_name))
    return selection


_FOCUS_FALLBACK = "the most memorable moment in the passage"


def place_rules(place: str) -> str:
    """The setting paragraph for the shared block, or "" when no place is known.

    The planner names where each passage stands. Without it the prompt model has
    only the passage to go on, and a passage that is pure dialogue names no place
    at all - which is how a forest camp became a room with a table and a hearth
    in 29 of 328 outdoor scenes. The passage still wins: the planner reads a
    chapter at a time and can be a shot behind, so a place the text contradicts
    is not to be drawn.
    """
    place = (place or "").strip().strip(".")
    if not place:
        return ""
    return ("- Setting: the passage stands in " + place + ". Keep the image in "
            "that kind of place, with its own ground, structures, and furniture. "
            "If the shot is a close-up of one thing, the setting is only what "
            "shows behind it. If the passage names or clearly shows a different "
            "place, the passage wins; never contradict it to match this line.")


def render_with_selection(role: str, passage: str, selection: Dict[str, str],
                          focus: str = "", place: str = "") -> str:
    """Compose a scene prompt from a captured selection rather than live settings.

    ``focus`` is the Shot Planner's phrase for this shot - "Rand running", "a print in the
    dirt", "the village square at dusk". The shared block asks for it ("The director has
    chosen a focus for this shot: <focus>") and for a long time nothing filled it in, so the
    instruction dangled and the prompt model had to work the subject out for itself. With no
    focus the sentence still reads.

    ``place`` is the planner's setting for the shot. It fills the shared block's
    ``<place_rules>`` marker, and that whole paragraph is dropped when no place is
    known, so a shared variant that does not carry the marker is unaffected.
    """
    shared = read_variant("shared", selection.get("shared", "shared"))
    fragment = read_variant(role, selection.get(role, role))
    text = assemble(shared, fragment).replace("<text>", passage)
    text = text.replace("<focus>", (focus or "").strip() or _FOCUS_FALLBACK)
    return text.replace("<place_rules>", place_rules(place))
