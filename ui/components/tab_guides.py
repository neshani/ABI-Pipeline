"""First-run per-tab guides.

The app is dense enough that a new user lands on a tab with no idea which
control to touch first. Each major tab gets a short, self-contained guide that
opens automatically the first time that tab is visited, and can be reopened at
any time from the tab's Guide button.

State lives in the global settings table:

    show_tab_guides  bool   auto-open guides on first visit (default True)
    tab_guides_seen  list   tab keys whose guide has already opened

Both are written directly here (not buffered through the Settings modal) so
"Don't show guides automatically" in a guide takes effect immediately and a
freshly seen tab never re-opens on the next render.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from nicegui import ui

from database.connection import get_setting, set_setting

SHOW_GUIDES_KEY = "show_tab_guides"
SEEN_GUIDES_KEY = "tab_guides_seen"

# Order here is also the reading order used by tests/help listings. Keys must
# match the tab labels used by render_project_tabs (plus the book workspace).
GUIDES: Dict[str, Dict[str, Any]] = {
    "Dashboard": {
        "title": "Dashboard",
        "icon": "dashboard",
        "subtitle": "Run the project end to end, one step at a time.",
        "sections": [
            {
                "icon": "record_voice_over",
                "title": "1 · Transcribe",
                "body": (
                    "Start transcription for volumes that still need a transcript. "
                    "The active STT engine and device come from Settings; this step "
                    "collapses once every volume is transcribed."
                ),
            },
            {
                "icon": "edit_note",
                "title": "2 · Generate prompts",
                "body": (
                    "Plans shots and writes one prompt per shot for the volumes that "
                    "need work. Open Options to narrow the scope or change the chunk "
                    "size (words per shot: higher means fewer, larger shots)."
                ),
            },
            {
                "icon": "face",
                "title": "3 · Character descriptions",
                "body": (
                    "When prompt generation finishes, bracketed [Name] tags are "
                    "scanned automatically. Open Characters to merge the cast and fill "
                    "descriptions. This is recommended, not a gate — images still render."
                ),
            },
            {
                "icon": "image",
                "title": "4 · Render images",
                "body": (
                    "Pick a style preset and workflow under Style & Workflows, then "
                    "render. Characters with no description render with placeholder looks."
                ),
            },
            {
                "icon": "table_rows",
                "title": "Volumes table & Overrides",
                "body": (
                    "Each volume row shows its stage status. Tick volumes to narrow step 2; "
                    "Overrides sets the shot planner mode per project or per volume."
                ),
            },
        ],
        "tip": (
            "Use Rollback Project to archive files and rebuild an earlier stage, and "
            "Sync with Disk after editing output files outside the app."
        ),
    },
    "Source Text": {
        "title": "Source Text",
        "icon": "menu_book",
        "subtitle": "Optional repair step: replace ASR transcripts with clean book text.",
        "sections": [
            {
                "icon": "folder_open",
                "title": "Add a source folder",
                "body": (
                    "Point the project at a folder containing EPUB files. Each volume "
                    "is matched to a source by title; when several match, pick the right "
                    "one from the dropdown."
                ),
            },
            {
                "icon": "auto_fix_high",
                "title": "Clean Up Transcripts",
                "body": (
                    "Replaces each matched transcript.txt with the book's own text "
                    "(spelling, punctuation and quotes) and rebuilds word timings so "
                    "quote timestamps keep working. The previous transcript is backed up "
                    "and can be reverted with the undo button."
                ),
            },
            {
                "icon": "spellcheck",
                "title": "Volumes without a source",
                "body": (
                    "Spelling corrections learned from matched sources can also repair "
                    "volumes that have no EPUB. Skip this tab entirely if your "
                    "transcripts already read cleanly."
                ),
            },
        ],
        "tip": (
            "Cleaning transcripts does not alter existing prompts or images; regenerate "
            "prompts from the Dashboard to pick up the cleaned text."
        ),
    },
    "Prompt-Gen Playground": {
        "title": "Prompt-Gen Playground",
        "icon": "science",
        "subtitle": "Edit the prompts the Shot Planner and prompt generator send.",
        "sections": [
            {
                "icon": "edit_note",
                "title": "Editor tab",
                "body": (
                    "The left rail lists prompt slots: Shared, Planner, Single, Wide, "
                    "Character and Insert. Pick a slot and variant, edit the text, then "
                    "Save it (or Save As a new variant). Unsaved drafts are kept per slot."
                ),
            },
            {
                "icon": "bolt",
                "title": "Test a draft",
                "body": (
                    "Run test sends the current draft over sampled chunks from a volume. "
                    "The Planner previews shot-type assignments; other slots compose "
                    "Shared + role. Nothing is written by a test."
                ),
            },
            {
                "icon": "compare_arrows",
                "title": "A/B Test and Full Chain",
                "body": (
                    "A/B Test compares two variants on the same passages. Full Chain runs "
                    "planner → role → prompt over one chapter, following the same "
                    "fallback path production uses."
                ),
            },
            {
                "icon": "sync",
                "title": "When changes apply",
                "body": (
                    "Saved prompts affect future shot planning and prompt generation. "
                    "Existing prompts.csv rows stay as they are until you regenerate them "
                    "(use Rollback Project on the Dashboard)."
                ),
            },
        ],
        "tip": (
            "Missing prompt files are re-seeded automatically on startup. A missing "
            "variant falls back to the base slot; Save As creates your own variant."
        ),
    },
    "Characters": {
        "title": "Characters",
        "icon": "face",
        "subtitle": "Two-step workflow: clean & merge the cast, then fill visual profiles.",
        "sections": [
            {
                "icon": "groups",
                "title": "1 · Clean & Merge",
                "body": (
                    "Start here. Merge duplicates and transcription misspellings, attach "
                    "nicknames as aliases, and review the suggested matches. The merge "
                    "keeps the selected profile's Base values and fills empty fields from "
                    "the source."
                ),
            },
            {
                "icon": "palette",
                "title": "2 · Visual Profiles",
                "body": (
                    "Switch here to fill descriptions and review traits. Use the lookup "
                    "buttons on a character (Search Web, Search Wiki, Search Book, Best "
                    "Guess) or Fill Descriptions for a bulk run. Findings are collected in "
                    "a cart first — nothing is written until you tick and apply them."
                ),
            },
            {
                "icon": "auto_fix_high",
                "title": "Fill Descriptions (bulk)",
                "body": (
                    "Sources run in order, only for characters still below the threshold: "
                    "Book text, Best guess, Reference file, Wiki and Web (MCP). Book text "
                    "and Best guess need no setup; the others are configured in the "
                    "dialog or Settings. Every run writes a report."
                ),
            },
            {
                "icon": "timeline",
                "title": "Traits & timeline",
                "body": (
                    "Each character has a Base profile (first appearance) plus change "
                    "points per book/chapter/shot. Edit a field to carry it forward. Lock "
                    "protects a profile; pinning a field keeps it rendering from Base. Use "
                    "the List filter and scope selector to work book by book."
                ),
            },
        ],
        "tip": (
            "The list filter narrows to Needs description or Fully known, and Prompt "
            "hits only hides characters with no bracketed tag. Reset Characters in the "
            "⋮ menu can clear traits or aliases without deleting rendered images."
        ),
    },
    "Style & Workflows": {
        "title": "Style & Workflows",
        "icon": "brush",
        "subtitle": "Per-shot-type art direction and the ComfyUI workflow that renders it.",
        "sections": [
            {
                "icon": "photo_library",
                "title": "Style sets",
                "body": (
                    "A style set (styles/<name>.json) is the Character base plus optional "
                    "overrides for Wide, Insert and Single. Browse picks a set; type a "
                    "name and press Save to store the base and all overrides together."
                ),
            },
            {
                "icon": "tune",
                "title": "Style & Workflow Definition",
                "body": (
                    "Choose a Shot Type to edit its prompt prefix, suffix, negative "
                    "prompt and node overrides. Character is the base; other shot types "
                    "inherit it until you override a field."
                ),
            },
            {
                "icon": "account_tree",
                "title": "Engine & Workflow Settings",
                "body": (
                    "Pick the ComfyUI base workflow (.json) and adjust its exposed "
                    "parameters. The small disk buttons save a value back to the workflow "
                    "or style set."
                ),
            },
            {
                "icon": "bolt",
                "title": "Style Playground",
                "body": (
                    "Test Style Preset renders sample passages from the chosen volume "
                    "and shot-type mode (Variety = one per role) so you can judge the "
                    "look before a batch. AI Toolkit copies a prompt pack or stitches a "
                    "contact sheet."
                ),
            },
        ],
        "tip": (
            "Pick a workflow before rendering a batch. On a fresh install the starter "
            "workflows listed in the setup wizard appear in ./workflows once it finishes."
        ),
    },
    "OIS Packager": {
        "title": "OIS Packager",
        "icon": "inventory_2",
        "subtitle": "Build OIS 1.3 illumination packs from rendered images and audio.",
        "sections": [
            {
                "icon": "description",
                "title": "Manifest metadata",
                "body": (
                    "Author, version, website, tags, content rating, curation level and "
                    "art type describe the pack. The global description can be applied to "
                    "all volumes in one click."
                ),
            },
            {
                "icon": "tune",
                "title": "Asset options",
                "body": (
                    "Optional cover injection as the first keyframe, chapter-bound image "
                    "timing, maximum image dimension and WebP quality."
                ),
            },
            {
                "icon": "inventory_2",
                "title": "Select volumes & build",
                "body": (
                    "Tick volumes that have rendered images and an audiobook file. Build "
                    "Illumination Packs writes a ZIP beside each audiobook; progress and "
                    "log output appear below."
                ),
            },
            {
                "icon": "sync",
                "title": "Volumes telemetry",
                "body": (
                    "Use the refresh icon in Project Volumes Telemetry to rescan rendered "
                    "counts and audio durations after a render finishes."
                ),
            },
        ],
        "tip": (
            "The packager does not render or generate prompts. Finish the Dashboard "
            "steps first; volumes with no rendered images are blocked."
        ),
    },
    "Book Workspace": {
        "title": "Book Workspace",
        "icon": "collections_bookmark",
        "subtitle": "Review renders, prompts and quotes for one volume.",
        "sections": [
            {
                "icon": "photo_library",
                "title": "Gallery",
                "body": (
                    "Cards show each shot with its render, quote and character tags. Use "
                    "the All / Unapproved / Missing filters, the shot-type dropdown and "
                    "search to narrow the grid, then click a card to open the review theater."
                ),
            },
            {
                "icon": "theater_comedy",
                "title": "Review theater",
                "body": (
                    "Step through the filtered queue with Prev/Next, Approve or Delete, "
                    "change a scene's shot type, or ask for a New Prompt. The help icon "
                    "lists the keyboard shortcuts."
                ),
            },
            {
                "icon": "edit_note",
                "title": "Prompt editor",
                "body": (
                    "Switch to Prompt to edit one scene's quote and visual prompt beside "
                    "its rendered image. Find & Replace and Bulk Clean Quotes tidy text "
                    "across the book; character chips open the profile manager."
                ),
            },
            {
                "icon": "refresh",
                "title": "Regen & Stop",
                "body": (
                    "Regen re-runs image generation for this volume; Stop halts the active "
                    "batch. The stop-at-end-of-book toggle pauses after the current volume "
                    "finishes."
                ),
            },
        ],
        "tip": (
            "Character description edits take effect at render time: use Regen after "
            "changing a profile, or purge stale renders from the character editor."
        ),
    },
}


def _as_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "on"):
        return True
    if text in ("false", "0", "no", "off", ""):
        return False
    return default


def guides_enabled() -> bool:
    """Whether to auto-open a tab's guide the first time it is visited."""
    return _as_bool(get_setting(SHOW_GUIDES_KEY, True), default=True)


def set_guides_enabled(enabled: bool) -> None:
    set_setting(SHOW_GUIDES_KEY, bool(enabled))


def seen_guides() -> List[str]:
    raw = get_setting(SEEN_GUIDES_KEY, [])
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = [raw] if raw else []
    if not isinstance(raw, (list, tuple, set)):
        return []
    return [str(k) for k in raw if isinstance(k, str) and k in GUIDES]


def mark_guide_seen(key: str) -> None:
    if key not in GUIDES:
        return
    seen = seen_guides()
    if key in seen:
        return
    seen.append(key)
    set_setting(SEEN_GUIDES_KEY, seen)


def reset_tab_guides() -> None:
    """Clear the seen list and turn automatic guides back on."""
    set_setting(SEEN_GUIDES_KEY, [])
    set_setting(SHOW_GUIDES_KEY, True)


def guide_for(key: str) -> Optional[Dict[str, Any]]:
    return GUIDES.get(key)


class TabGuideDialog:
    """One reusable guide modal for a page (project workspace or book view)."""

    def __init__(self) -> None:
        self.current_key = ""
        with ui.dialog() as self.dialog, ui.card().classes(
                'w-full max-w-xl p-5 rounded-xl gap-4 bg-white shadow-xl'):
            self.content()

    @ui.refreshable
    def content(self) -> None:
        guide = guide_for(self.current_key)
        if not guide:
            return

        with ui.row().classes('w-full items-start gap-3 flex-nowrap min-w-0'):
            with ui.row().classes(
                    'w-10 h-10 rounded-xl bg-blue-50 text-blue-600 '
                    'items-center justify-center shrink-0'):
                ui.icon(guide.get("icon", "help_outline"), size='22px')
            with ui.column().classes('gap-0 flex-1 min-w-0'):
                ui.label(f'{guide["title"]} guide').classes(
                    'text-base font-bold text-slate-800 leading-tight')
                ui.label(guide.get("subtitle", "")).classes(
                    'text-[11px] text-slate-500 leading-snug whitespace-normal')
            ui.button(icon='close', on_click=self.dialog.close).props(
                'flat round dense size=sm').classes('text-slate-400 shrink-0')

        with ui.column().classes('w-full gap-3'):
            for section in guide.get("sections", []):
                with ui.row().classes(
                        'w-full items-start gap-3 flex-nowrap min-w-0 '
                        'bg-slate-50/80 border border-slate-100 rounded-lg p-2.5'):
                    ui.icon(section.get("icon", "check_circle"), size='18px').classes(
                        'text-blue-500 shrink-0 mt-0.5')
                    with ui.column().classes('gap-0.5 flex-1 min-w-0'):
                        ui.label(section.get("title", "")).classes(
                            'text-xs font-bold text-slate-700 leading-tight')
                        ui.label(section.get("body", "")).classes(
                            'text-[11px] text-slate-500 leading-snug whitespace-normal')

        tip = (guide.get("tip") or "").strip()
        if tip:
            with ui.row().classes(
                    'w-full items-start gap-2 flex-nowrap min-w-0 '
                    'bg-amber-50 border border-amber-200 rounded-lg p-2.5'):
                ui.icon('lightbulb', size='16px').classes('text-amber-600 shrink-0 mt-0.5')
                ui.label(tip).classes(
                    'text-[11px] text-amber-900 leading-snug whitespace-normal min-w-0')

        with ui.row().classes(
                'w-full items-center justify-between gap-3 flex-wrap pt-1 '
                'border-t border-slate-100'):
            ui.checkbox(
                "Don't show guides automatically",
                value=not guides_enabled(),
                on_change=lambda e: set_guides_enabled(not bool(e.value)),
            ).classes('text-[11px] text-slate-500').props('dense') \
                .tooltip('Reopen any tab guide from the Guide button beside the tabs.')
            ui.button('Got it', icon='check', on_click=self.dialog.close).classes(
                'bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold px-4')

    def open(self, key: str, *, mark_seen: bool = True) -> bool:
        if key not in GUIDES:
            return False
        if mark_seen:
            mark_guide_seen(key)
        self.current_key = key
        self.content.refresh()
        self.dialog.open()
        return True

    def maybe_open(self, key: str) -> bool:
        """Open ``key``'s guide once, when guides are enabled and it is unseen."""
        if key not in GUIDES or not guides_enabled():
            return False
        if key in seen_guides():
            return False
        mark_guide_seen(key)
        return self.open(key, mark_seen=False)
