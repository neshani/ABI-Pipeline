import asyncio
import os
from pathlib import Path
from nicegui import ui, app
from sqlmodel import Session, select
from database.models import Project, Book
from ui import state
from database.connection import get_setting, engine
from ui.components.tab_guides import TabGuideDialog

# Shared Playground render methods
from ui.pages.project.style_playground import render_style_playground_tab, open_style_chooser_modal_globally
from ui.pages.project.prompt_playground import render_prompt_playground_tab, list_stored_templates, load_template_by_name

STAGES = ["Imported", "Transcription", "Prompt Gen", "Image Gen"]


def _refresh_cleanup_progress() -> None:
    """Refresh the transcript-cleanup dialog, if it still exists.

    A cleanup run is a long-lived async task. If the panel re-renders mid-run
    (e.g. the user switches tabs) the dialog's slot is deleted, so refreshing it
    raises ``RuntimeError``. The run itself is unaffected - progress state lives
    in ``ui.state`` and is re-rendered when the panel comes back.
    """
    callback = getattr(state, "cleanup_refresh", None)
    if callback is None:
        return
    try:
        callback()
    except RuntimeError:
        pass

def get_active_stage_idx(status: str) -> int:
    mapping = {
        "Imported": 0,
        "Transcribing": 1,
        "Transcribed": 2,
        "Generating Prompts": 2,
        "Prompts Created": 3,
        "Rendering Images": 3,
        "Images Created": 3,
        "Proofreading": 3,
        "Finished": 3
    }
    return mapping.get(status, 0)


# --- stage-scoped re-run ----------------------------------------------------
# The dialog is built in render_project_tabs (which is not a refresh path) but
# opened from the analysis card, which is refreshable. Module state is the bridge:
# a closure would capture the first render's dialog, and a dialog built inside the
# card would be duplicated on every refresh.
_rerun_dialog = None
_rerun_body = None
_rerun_checks: dict = {}
_rerun_book_id = None
_rerun_start_cb = None
_rerun_project_id = None

STAGE_ROWS = (
    ("gather", "Quotes",
     "Finds and attributes the descriptions. Needs a current scene map."),
    ("extract", "Traits and cast",
     "Re-sorts the existing quotes and rewrites the timeline events."),
)


def open_stage_rerun(book_id: int, book_dir) -> None:
    """Populate the stage picker for one book and open it."""
    global _rerun_book_id, _rerun_checks
    from services import character_analysis

    if _rerun_dialog is None or _rerun_body is None:
        # The dialog is built at page load, before this card renders, so this is
        # defensive only: return rather than raise from an event handler.
        return
    status = character_analysis.analysis_stage_status(book_dir)
    _rerun_book_id = book_id
    _rerun_checks = {}
    _rerun_body.clear()
    with _rerun_body:
        for stage, label, hint in STAGE_ROWS:
            info = status.get(stage, {})
            record = info.get("record") or {}
            partial = int(info.get("partial") or 0)
            if info.get("current"):
                detail = "up to date"
            elif partial:
                detail = f"{partial} unit(s) saved - resumes where it stopped"
            elif not record and info.get("artifact"):
                detail = "exists, but built before stage records"
            elif not record:
                detail = "never run"
            else:
                detail = "stale: " + ", ".join(info.get("reasons") or ["changed"])
            box = ui.checkbox(label, value=not info.get("current"))
            box.classes('text-xs').tooltip(hint)
            _rerun_checks[stage] = box
            ui.label(detail).classes('text-[9px] text-slate-500 pl-6 -mt-1')
    _rerun_dialog.open()


def confirm_stage_rerun() -> None:
    """Launch the selected stages for the book the picker is pointing at."""
    chosen = [stage for stage, box in _rerun_checks.items()
              if getattr(box, "value", False)]
    if not chosen:
        ui.notify("Pick at least one stage to re-run.", type="warning")
        return
    if _rerun_start_cb and _rerun_book_id is not None:
        _rerun_start_cb(_rerun_project_id, [_rerun_book_id], chosen)
    if _rerun_dialog is not None:
        _rerun_dialog.close()


def execute_project_rollback_io(project_id: int, choice: str) -> None:
    """Safely renames and archives files on disk depending on the user's rollback selection."""
    import datetime
    from sqlmodel import Session
    from database.connection import engine
    from database.models import Project, Book
    
    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            state.add_console_log("[Rollback-Engine] Error: Project not found.")
            return
        project_name = project.name
        books = session.exec(select(Book).where(Book.project_id == project_id)).all()
        
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_base = Path(get_setting("output_dir", "./output")).resolve()
    
    state.add_console_log(f"[Rollback-Engine] Initiating file archiver for project: {project_name} (Choice: {choice})")
    
    for book in books:
        book_dir = output_base / project_name / book.name
        if not book_dir.exists():
            state.add_console_log(f"[Rollback-Engine] Directory not found for book: {book.name}")
            continue
            
        state.add_console_log(f"[Rollback-Engine] Processing on-disk assets for book: {book.name}")
            
        # Choices cascade logically to maintain functional data constraints:
        # - "transcripts": Archives transcript.txt, prompts.csv, shot_plan.csv, and images/
        # - "prompts": Archives prompts.csv, shot_plan.csv, and images/
        # - "images": Archives images/
        
        # 1. Archive transcripts
        if choice == "transcripts":
            transcript_path = book_dir / "transcript.txt"
            if transcript_path.exists():
                new_transcript = book_dir / f"transcript_backup_{timestamp}.txt"
                try:
                    transcript_path.rename(new_transcript)
                    state.add_console_log(f"[Rollback-Engine] Archived transcript to: {new_transcript.name}")
                except Exception as e:
                    state.add_console_log(f"[Rollback-Engine] Error archiving transcript.txt: {str(e)}")
                    
        # 2. Archive prompts (Choice of either "transcripts" or "prompts" wipes prompt-level states)
        if choice in ("transcripts", "prompts"):
            prompts_path = book_dir / "prompts.csv"
            if prompts_path.exists():
                new_prompts = book_dir / f"prompts_backup_{timestamp}.csv"
                try:
                    prompts_path.rename(new_prompts)
                    state.add_console_log(f"[Rollback-Engine] Archived prompts to: {new_prompts.name}")
                except Exception as e:
                    state.add_console_log(f"[Rollback-Engine] Error archiving prompts.csv: {str(e)}")
                    
        # 3. Archive the shot plan wherever the prompts go. It is LLM output
        # derived from the same transcript and planner prompt, so a regenerated
        # prompts.csv must not inherit the previous run's shot choices. (Only
        # chunk size and the planner prompt digest are checked for reuse, so a
        # re-transcribed book would otherwise keep a plan for the old text.)
        # A resumed planning checkpoint goes with it: it holds the same plan, in
        # chapters, and would otherwise silently carry the old choices forward.
        if choice in ("transcripts", "prompts"):
            for plan_file in (book_dir / "shot_plan.csv",
                              book_dir / "shot_plan.partial.jsonl"):
                if not plan_file.exists():
                    continue
                new_plan = book_dir / f"{plan_file.stem}_backup_{timestamp}{plan_file.suffix}"
                try:
                    plan_file.rename(new_plan)
                    state.add_console_log(f"[Rollback-Engine] Archived {plan_file.name} to: {new_plan.name}")
                except Exception as e:
                    state.add_console_log(f"[Rollback-Engine] Error archiving {plan_file.name}: {str(e)}")

        # 4. Archive rendered images (All options archive generated visual records)
        images_dir = book_dir / "images"
        if images_dir.exists() and images_dir.is_dir():
            new_images = book_dir / f"images_backup_{timestamp}"
            try:
                images_dir.rename(new_images)
                state.add_console_log(f"[Rollback-Engine] Archived images folder to: {new_images.name}")
            except Exception as e:
                state.add_console_log(f"[Rollback-Engine] Error archiving images folder: {str(e)}")

        # 5. The approvals in prompts.csv were a review of the images archived
        # above. A regenerated image has not been looked at, so it must not
        # arrive already ticked - the same rule the workspace applies when a
        # single image is deleted. Only the images-only rollback keeps
        # prompts.csv; the wider ones archive it, approvals and all.
        if choice == "images":
            from services.prompt_engine import clear_prompt_approvals
            cleared = clear_prompt_approvals(book_dir / "prompts.csv")
            if cleared:
                state.add_console_log(
                    f"[Rollback-Engine] Cleared {cleared} approval(s) in '{book.name}': "
                    f"the images they referred to were archived.")

    state.add_console_log("[Rollback-Engine] State rollback file archival step complete.")


def execute_project_delete_io(project_id: int) -> bool:
    """Deletes a project, its child books and chapters from DB, and completely wipes its output directory."""
    import shutil
    from sqlmodel import Session
    from database.connection import engine, get_setting
    from database.models import Project, Book, Chapter
    
    try:
        with Session(engine) as session:
            project = session.get(Project, project_id)
            if not project:
                state.add_console_log(f"[Delete-Engine] Error: Project ID {project_id} not found.")
                return False
                
            project_name = project.name
            state.add_console_log(f"[Delete-Engine] Initiating full wipe for project: {project_name}")
            
            # Fetch all books in the project
            books = session.exec(select(Book).where(Book.project_id == project_id)).all()
            for book in books:
                # Delete chapters of each book
                chapters = session.exec(select(Chapter).where(Chapter.book_id == book.id)).all()
                for chapter in chapters:
                    session.delete(chapter)
                session.delete(book)
                
            session.delete(project)
            session.commit()
            
        # Wipe the output directory on disk
        output_base = Path(get_setting("output_dir", "./output")).resolve()
        project_dir = output_base / project_name
        if project_dir.exists() and project_dir.is_dir():
            shutil.rmtree(project_dir)
            state.add_console_log(f"[Delete-Engine] Successfully deleted directory: {project_dir}")
        else:
            state.add_console_log(f"[Delete-Engine] Directory not found or already deleted: {project_dir}")
            
        state.add_console_log(f"[Delete-Engine] Project {project_name} deleted from database and disk.")
        return True
    except Exception as e:
        state.add_console_log(f"[Delete-Engine] Error during project deletion: {str(e)}")
        return False


def rescan_project_database_state(project_id: int, force: bool = False) -> None:
    """Invokes sync operations across all project books to dynamically align database indexes with flat files."""
    from services.sync_engine import sync_book_from_disk
    from database.connection import touch_project
    from services.transcription import active_projects
    
    # Determine active tasks for this specific project to skip destructive disk syncs
    is_transcribing = False
    if active_projects:
        if isinstance(active_projects, dict):
            is_transcribing = project_id in active_projects
        elif isinstance(active_projects, (set, list)):
            is_transcribing = project_id in active_projects or str(project_id) in active_projects

    is_prompt_gen = getattr(state, "prompt_gen_active", False) and state.active_project_id == project_id
    is_image_gen = getattr(state, "image_gen_active", False) and state.active_project_id == project_id

    skip_sync = (is_transcribing or is_prompt_gen or is_image_gen) and not force

    with Session(engine) as session:
        project = session.get(Project, project_id)
        if not project:
            state.add_console_log(f"[Sync-Engine] Error: Project ID {project_id} not found.")
            return

        if not skip_sync:
            books = session.exec(select(Book).where(Book.project_id == project_id)).all()
            for b in books:
                sync_book_from_disk(b.id, session)
            session.refresh(project)
        else:
            state.add_console_log(f"[Sync-Engine] Active pipeline process detected. Bypassing disk rescan to preserve runtime progress.")
            
            # Re-force active workflow statuses in the DB in case of transient state mismatch
            if is_transcribing and project.status != "Transcribing":
                project.status = "Transcribing"
                session.add(project)
            elif is_prompt_gen and project.status != "Generating Prompts":
                project.status = "Generating Prompts"
                session.add(project)
            elif is_image_gen and project.status != "Rendering Images":
                project.status = "Rendering Images"
                session.add(project)

        # Synchronize local UI state
        state.project_status = project.status
        
        # Restore active execution properties so global timers can track progress transitions cleanly
        if is_transcribing and not force:
            state.active_task_type = "transcription"
        elif is_prompt_gen and not force:
            state.active_task_type = "prompt_gen"
        elif is_image_gen and not force:
            state.active_task_type = "image_gen"
        else:
            if state.active_project_id == project_id:
                state.active_task_type = None

        session.commit()
        
    # Touch the project to synchronize modified_at both in database and disk
    touch_project(project_id)


def render_transcription_step_view(project, books, start_transcribe_cb, stop_transcribe_cb,
                                   progress=None):
    """Step 1: speech-to-text transcription — the first action of a project."""
    progress = progress or {}
    missing = progress.get("transcripts_missing") or []
    transcribing = bool(progress.get("transcribing", False)
                        or state.project_status == "Transcribing")
    total = len(books)

    if not missing and not transcribing:
        with ui.card().classes(_step_card_style("done")):
            with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
                _step_badge("1", "done")
                ui.icon('record_voice_over', size='sm', color='emerald-600')
                ui.label('Transcribe').classes('text-sm font-bold text-slate-800')
                ui.label(f"All {total} volume(s) transcribed.").classes(
                    'text-[10px] font-semibold text-emerald-700')
        return

    with ui.card().classes(_step_card_style("active")):
        with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
            _step_badge("1", "active")
            ui.icon('record_voice_over', size='sm', color='blue-600')
            ui.label('Transcribe').classes('text-sm font-bold text-slate-800')
            if transcribing:
                ui.spinner(size='sm', color='blue')
                ui.label('Transcribing audio files in background...').classes(
                    'text-[10px] font-semibold text-blue-700 animate-pulse')
                ui.label().classes('flex-1 min-w-2')
                ui.button('Stop Transcription', icon='stop', color='red',
                          on_click=lambda: stop_transcribe_cb(project.id)) \
                    .classes('px-4 font-semibold text-xs')
            else:
                ui.label(f"{len(missing)} of {total} volume(s) still need a transcript").classes(
                    'text-[10px] text-slate-500')

        ui.label('The local STT pipeline scans and transcribes audiobook track files '
                 'into chapter-level transcript.txt files.').classes('text-xs text-slate-500')

        with ui.row().classes(
                'w-full items-center gap-3 bg-blue-50/50 p-2 rounded-lg '
                'border border-blue-100/50 min-w-0'):
            ui.icon('info', color='blue', size='sm')
            ui.label(
                f'Active STT Config: {get_setting("stt_engine", "ABI-Subtitles")} | '
                f'Device: {get_setting("stt_device", "GPU/CUDA")}'
            ).classes('text-xs font-semibold text-slate-700 min-w-0 truncate')

        # Contextual warning card dynamically bound to the pending restart state
        with ui.card().classes('w-full bg-amber-50 border border-amber-200 p-3 rounded-xl gap-2') \
                .bind_visibility_from(state, 'needs_restart'):
            with ui.row().classes('items-center gap-2 text-amber-900 font-bold text-xs'):
                ui.icon('warning', size='18px', color='amber')
                ui.label('Engine Ready — App Restart Required')
            ui.label(
                "Dynamic transcription libraries were successfully installed but cannot be loaded in this session. "
                "Please shut down and restart the application cleanly to initialize the transcription engine."
            ).classes('text-[11px] text-amber-800 leading-normal')
            with ui.row().classes('w-full justify-end mt-1'):
                async def do_shutdown():
                    ui.notify("Shutting down cleanly... Please restart from your launcher.", type="warning", timeout=5)
                    await asyncio.sleep(1.5)
                    app.shutdown()
                ui.button(
                    'Shutdown App Safely',
                    icon='power_settings_new',
                    on_click=do_shutdown
                ).classes('bg-amber-600 text-white font-semibold text-xs')

        if not transcribing:
            with ui.row().classes(
                    'w-full justify-between items-center gap-3 flex-wrap min-w-0'):
                ui.label('Awaiting transcription pipeline initiation.').classes(
                    'text-[10px] text-slate-400')
                start_btn = ui.button(
                    'Start Transcription',
                    icon='play_arrow',
                    on_click=lambda: start_transcribe_cb(project.id)
                ).classes('bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-4')
                # Safe-guard action execution by binding its availability inversely to needs_restart
                start_btn.bind_enabled_from(state, 'needs_restart', backward=lambda x: not x)


PIPELINE_STAGES = ("prompts",)

_STAGE_TITLE = {
    "prompts": "Prompts",
}

_STAGE_HINT = {
    "prompts": "One prompt per shot, planned and written in one pass. Resumes at the first "
               "shot that has no row yet.",
}


def _fmt_minutes(total: float) -> str:
    """``~1h 40m`` for an estimate. Always approximate, always prefixed."""
    if not total or total <= 0:
        return "-"
    if total < 55:
        return f"~{int(round(total))}m"
    return f"~{int(total // 60)}h {int(round(total % 60)):02d}m"


# Cell presentation. `ok` is the only state that needs no work; everything else
# is unfinished (missing/partial), out of date (stale) or cannot run (blocked).
# The colour carries that, the tooltip carries the reason.
_CELL_STYLE = {
    "ok": ("check_circle", "text-emerald-500"),
    "unrecorded": ("help", "text-amber-500"),
    "stale": ("warning", "text-amber-500"),
    "partial": ("incomplete_circle", "text-amber-500"),
    "missing": ("radio_button_unchecked", "text-slate-300"),
    "blocked": ("block", "text-rose-400"),
    "off": ("remove", "text-slate-300"),
}


def _cell_text(stage: str, row: dict) -> str:
    """The few characters a status cell shows. The reason lives in the tooltip."""
    info = row.get(stage) or {}
    kind = info.get("state", "missing")
    if stage == "prompts" and kind in ("ok", "partial"):
        total = info.get("total") or 0
        return f"{info.get('rows', 0)}/{total}" if total else str(info.get("rows", 0))
    if info.get("short"):
        # A blocked/stale stage with a two-word reason ("map changed", "size
        # changed"): the cell says why, the tooltip says the whole sentence.
        return info["short"]
    if stage == "images":
        done, expected = info.get("done", 0), info.get("expected", 0)
        return f"{done}/{expected}" if expected else str(done)
    return {
        "ok": "ready", "unrecorded": "no record", "stale": "stale",
        "partial": "in progress", "missing": "-", "blocked": "blocked",
        "off": "off",
    }.get(kind, "-")


def render_transcript_approval_banner(project, ordered_books, output_base, refresh):
    """Warn about transcripts nobody has approved, and offer to approve them.

    Kept from the old Phase 2 card: an unapproved transcript may still contain
    boilerplate or a table of contents, and prompt generation would read it as
    narrative.
    """
    unapproved = [b for b in ordered_books
                  if (output_base / project.name / b.name / "transcript.txt").exists()
                  and not (output_base / project.name / b.name / ".transcript_approved").exists()]
    if not unapproved:
        return

    def approve_all():
        count = 0
        for b in unapproved:
            marker = output_base / project.name / b.name / ".transcript_approved"
            try:
                marker.touch()
                count += 1
            except Exception as ex:
                state.add_console_log(f"[Dashboard] Could not approve {b.name}: {ex}")
        if count:
            ui.notify(f"Approved {count} volume transcript(s).", type="positive")
            rescan_project_database_state(project.id)
            refresh()
        else:
            ui.notify("Nothing could be approved.", type="info")

    with ui.row().classes('w-full items-center gap-3 bg-amber-50 p-2 rounded-lg border border-amber-200'):
        ui.icon('warning', color='amber', size='sm')
        with ui.column().classes('gap-0 flex-1 min-w-0'):
            ui.label('Unapproved transcripts').classes('text-[11px] font-bold text-amber-800')
            ui.label(', '.join(b.name for b in unapproved)).classes(
                'text-[10px] text-amber-700 leading-snug break-words w-full')
        ui.button('Approve All', icon='done_all', on_click=approve_all) \
            .classes('shrink-0 bg-amber-600 hover:bg-amber-700 text-white font-bold text-[10px] px-3 py-1 rounded')


def render_pipeline_table(project, ordered_books, rows_by_id, dirs_by_id,
                          *, start_pipeline_cb, start_analysis_cb, refresh):
    """One row per volume: reading order, side flag, and the four stages.

    This replaces the old status-gated cards, which chose between phases on
    ``Project.status``. A status word cannot represent "15 books, each at its own
    point", and the old cards hid the cast controls exactly when re-running them
    was most useful.
    """
    from services import pipeline_status

    def open_book_workspace(book_id: int) -> None:
        """Open this volume's workspace, the same way the sidebar does."""
        callback = getattr(state, "select_book_cb", None)
        if callback is None:
            ui.notify("Book workspace navigation is unavailable.", type="warning")
            return
        callback(book_id)

    def move_book(book_id: int, delta: int) -> None:
        ids = [b.id for b in ordered_books]
        index = ids.index(book_id)
        target = index + delta
        if target < 0 or target >= len(ids):
            return
        ids[index], ids[target] = ids[target], ids[index]
        # Renumber contiguously: reading order is the axis that drives cross-book
        # description inheritance, and a duplicate or a zero is a silent bug there.
        with Session(engine) as session:
            for position, bid in enumerate(ids, start=1):
                db_book = session.get(Book, bid)
                if db_book:
                    db_book.book_order = position
                    session.add(db_book)
            session.commit()
        refresh()

    def toggle_side(book_id: int, value: bool) -> None:
        with Session(engine) as session:
            db_book = session.get(Book, book_id)
            if db_book:
                db_book.is_side_story = bool(value)
                session.add(db_book)
                session.commit()
        ui.notify("Side-story flag updated.", type="info")

    def toggle_selected(book_id: int, value: bool) -> None:
        selected = set(state.pipeline_selected_books or [])
        if value:
            selected.add(book_id)
        else:
            selected.discard(book_id)
        state.pipeline_selected_books = sorted(selected)
        refresh()

    def toggle_all(value: bool) -> None:
        state.pipeline_selected_books = [b.id for b in ordered_books] if value else []
        refresh()

    all_selected = bool(ordered_books) and all(
        b.id in (state.pipeline_selected_books or []) for b in ordered_books)

    with ui.card().classes('w-full border shadow-sm bg-white gap-0 p-0 overflow-x-auto'):
        with ui.row().classes('w-full items-center gap-2 px-3 py-1.5 bg-slate-50 border-b'):
            ui.checkbox(value=all_selected, on_change=lambda e: toggle_all(bool(e.value))) \
                .props('dense size=sm').classes('w-5').tooltip(
                'Tick volumes to narrow Run to just those; tick none to run the '
                'whole project.')
            ui.label('').classes('w-5')
            ui.label('Volume').classes(
                'flex-1 text-[9px] font-bold uppercase tracking-wider text-slate-400')
            ui.label('Prompts').classes(
                'w-20 text-[9px] font-bold uppercase tracking-wider text-slate-400')
            ui.label('Images').classes(
                'w-20 text-[9px] font-bold uppercase tracking-wider text-slate-400')
            ui.label('').classes('w-16')

        for position, b in enumerate(ordered_books, start=1):
            row = rows_by_id[b.id]
            b_dir = dirs_by_id[b.id]
            with ui.row().classes('w-full items-center gap-2 px-3 py-1 border-b '
                                  'border-slate-100 hover:bg-slate-50/60'):
                ui.checkbox(
                    value=b.id in (state.pipeline_selected_books or []),
                    on_change=lambda e, bid=b.id: toggle_selected(bid, bool(e.value)),
                ).props('dense size=sm').classes('w-5').tooltip(
                    'Include this volume in Run')

                with ui.column().classes('gap-0 w-5'):
                    ui.button(icon='keyboard_arrow_up',
                              on_click=lambda _, bid=b.id: move_book(bid, -1)) \
                        .props('flat dense round size=xs').classes(
                            'text-slate-300 hover:text-slate-700 h-3')
                    ui.button(icon='keyboard_arrow_down',
                              on_click=lambda _, bid=b.id: move_book(bid, 1)) \
                        .props('flat dense round size=xs').classes(
                            'text-slate-300 hover:text-slate-700 h-3')

                with ui.row().classes('flex-1 items-center gap-2 min-w-0'):
                    ui.label(f"{position}.").classes('text-[9px] text-slate-400 w-4 text-right')
                    ui.label(b.name).classes(
                        'text-[11px] font-medium text-slate-700 truncate cursor-pointer '
                        'hover:text-blue-700 hover:underline') \
                        .tooltip("Open this volume's workspace") \
                        .on('click', lambda _, bid=b.id: open_book_workspace(bid))
                    if getattr(b, "is_side_story", False):
                        ui.label('side').classes(
                            'text-[8px] font-bold uppercase tracking-wide bg-violet-100 '
                            'text-violet-700 px-1.5 py-0.5 rounded').tooltip(
                            'Side story: inherits descriptions from earlier volumes and is '
                            'skipped by later ones. Click to clear.').on(
                            'click', lambda _=None, bid=b.id: toggle_side(bid, False))
                    if row.get("chunker_version") == 1:
                        ui.label('old packer').classes(
                            'text-[8px] font-bold uppercase tracking-wide bg-slate-200 '
                            'text-slate-600 px-1.5 py-0.5 rounded').tooltip(
                            'Generated by the greedy linear packer that shipped before '
                            'the scene map was removed. Its prompts can only be extended by '
                            'that packer until the volume is archived and rebuilt.')

                for stage in ("prompts", "images"):
                    info = row.get(stage) or {}
                    kind = info.get("state", "missing")
                    icon, colour = _CELL_STYLE.get(kind, _CELL_STYLE["missing"])
                    with ui.row().classes('w-20 items-center gap-1').tooltip(
                            info.get("detail") or _STAGE_TITLE.get(stage, stage.title())):
                        ui.icon(icon, size='14px').classes(colour)
                        ui.label(_cell_text(stage, row)).classes(
                            'text-[10px] '
                            + ('text-slate-400' if kind in ('missing', 'off') else 'text-slate-600'))

                with ui.row().classes('w-16 items-center justify-end gap-0'):
                    missing_stages = [
                        stage for stage in PIPELINE_STAGES
                        if pipeline_status.needs_work(row, stage)
                    ]
                    run_btn = ui.button(
                        icon='play_arrow',
                        on_click=lambda _, bid=b.id, stages=missing_stages:
                            start_pipeline_cb(project.id, [bid], stages),
                    ).props('flat dense round size=sm').classes('text-blue-600')
                    run_btn.tooltip(f"Run {', '.join(_STAGE_TITLE[s].lower() for s in missing_stages)}"
                                    if missing_stages else 'This volume is up to date')
                    if not missing_stages:
                        run_btn.disable()

                    with ui.button(icon='more_horiz').props('flat dense round size=sm') \
                            .classes('text-slate-400'):
                        with ui.menu().classes('p-1 w-64 shadow-lg rounded-xl border'):
                            ui.button(
                                'Re-run stages...',
                                icon='replay',
                                on_click=lambda _=None, bid=b.id, bdir=b_dir:
                                    open_stage_rerun(bid, bdir),
                            ).props('flat dense align=left').classes(
                                'text-xs text-slate-700 w-full justify-start').tooltip(
                                'Pick individual stages of the retired cast pass; '
                                'everything else is reused. Needs a scene map, so it '
                                'only applies to volumes built before maps were removed.')
                            if not getattr(b, "is_side_story", False):
                                ui.button(
                                    'Mark as side story',
                                    icon='call_split',
                                    on_click=lambda _=None, bid=b.id: toggle_side(bid, True),
                                ).props('flat dense align=left').classes(
                                    'text-xs text-slate-700 w-full justify-start').tooltip(
                                    'Inherits descriptions from earlier volumes; later '
                                    'volumes skip it.')


def _step_card_style(step_state: str) -> str:
    base = 'w-full border shadow-sm p-3 gap-2 '
    if step_state == "active":
        return base + 'bg-white border-blue-200'
    if step_state == "done":
        return base + 'bg-emerald-50/50 border-emerald-200'
    return base + 'bg-slate-50/70 border-slate-200'


def _step_badge(number: str, step_state: str) -> None:
    style = ('w-6 h-6 rounded-full text-[11px] font-black flex items-center '
             'justify-center shrink-0 ')
    if step_state == "active":
        style += 'bg-primary text-white'
    elif step_state == "done":
        style += 'bg-emerald-500 text-white'
    else:
        style += 'bg-slate-200 text-slate-500'
    ui.label(number).classes(style)


def _open_characters_tab() -> None:
    """Switch the project workspace to the Characters tab."""
    callback = getattr(state, "select_project_tab_cb", None)
    if callback is None:
        ui.notify("Open the Characters tab from the bar above.", type="info")
        return
    try:
        callback("Characters")
    except Exception as ex:
        state.add_console_log(f"[Dashboard] Could not open Characters tab: {ex}")


def _dashboard_progress(project, ordered_books, rows_by_id) -> dict:
    """Project-level stage state driving the stepped dashboard.

    Everything is derived from the per-volume snapshots the table already
    computes, plus one batched read of the character profiles. Nothing new is
    persisted: a refresh recomputes the same picture from disk and the database.
    """
    from services import pipeline_status
    from services import description_runner

    transcripts_missing = [
        b for b in ordered_books
        if ((rows_by_id[b.id].get("transcript") or {}).get("state") != "ok")]
    transcripts_ready = not transcripts_missing
    prompt_needing = [b for b in ordered_books
                      if pipeline_status.needs_work(rows_by_id[b.id], "prompts")]
    prompts_exist = any(
        int((rows_by_id[b.id].get("prompts") or {}).get("rows") or 0) > 0
        for b in ordered_books)
    images_done = sum(int((rows_by_id[b.id].get("images") or {}).get("done") or 0)
                      for b in ordered_books)
    images_expected = sum(int((rows_by_id[b.id].get("images") or {}).get("expected") or 0)
                          for b in ordered_books)

    threshold = int(getattr(state, "bulk_threshold", 0) or 0)
    try:
        characters = description_runner.coverage_summary(project.id, threshold)
    except Exception as ex:
        state.add_console_log(f"[Dashboard] Could not count characters: {ex}")
        characters = {"total": 0, "needs": 0, "described": 0}

    transcribing = bool(state.project_status == "Transcribing")
    prompts_running = bool(getattr(state, "pipeline_active", False)
                           or getattr(state, "prompt_gen_active", False)
                           or getattr(state, "analysis_active", False))
    images_running = bool(getattr(state, "image_gen_active", False)
                          or state.project_status == "Rendering Images")

    if transcribing or not transcripts_ready:
        active_step = 1
    elif prompts_running or prompt_needing:
        active_step = 2
    elif images_running:
        active_step = 4
    elif prompts_exist and characters["total"] > 0 and characters["needs"] > 0:
        active_step = 3
    elif prompts_exist and images_done < images_expected:
        active_step = 4
    else:
        active_step = None

    return {
        "transcripts_missing": transcripts_missing,
        "transcripts_ready": transcripts_ready,
        "transcribing": transcribing,
        "prompt_needing": prompt_needing,
        "prompts_exist": prompts_exist,
        "images_done": images_done,
        "images_expected": images_expected,
        "characters": characters,
        "prompts_running": prompts_running,
        "images_running": images_running,
        "active_step": active_step,
    }


def render_chunk_size_control(project, ordered_books, refresh, *, disabled=False):
    """Words-per-shot control for the prompt step, with its invalidation scope."""
    from services import pipeline_manifest
    from services import pipeline_status

    def handle_chunk_size_change(val: int):
        if not val or val < 50:
            val = 50
        state.playground_chunk_size = int(val)
        from services.project_settings import save_project_settings_to_disk
        if state.active_project_id:
            save_project_settings_to_disk(state.active_project_id)
        state._stats_cache.clear()
        pipeline_status.clear_cache()
        if hasattr(state, "stats_refresh_callback") and state.stats_refresh_callback:
            try:
                state.stats_refresh_callback()
            except Exception as ex:
                state.add_console_log(f"[Dashboard] Error refreshing stats: {ex}")
        ui.notify(f"Words per shot: {val}.", type="info")
        refresh()

    def handle_chunk_size_blur(e):
        # Commit on blur, not on every keystroke: refreshing from on_change
        # rebuilds the panel mid-typing and steals focus from the input.
        try:
            val = int(e.sender.value)
        except (TypeError, ValueError):
            val = state.playground_chunk_size
        val = max(50, min(2000, val))
        if val != state.playground_chunk_size:
            handle_chunk_size_change(val)
        elif e.sender.value != val:
            e.sender.set_value(val)

    # The blast radius is real (pipeline_manifest.check refuses a mismatch
    # rather than mixing two coordinate systems), so it is stated here instead
    # of being discovered as a red cell later.
    affected = 0
    for b in ordered_books:
        manifest = pipeline_manifest.read(
            Path(get_setting("output_dir", "./output")).resolve()
            / project.name / b.name)
        if manifest.get("chunk_words") not in (None, state.playground_chunk_size):
            affected += 1

    with ui.row().classes(
            'w-full items-center gap-3 bg-slate-50 p-2 rounded-lg border min-w-0'):
        ui.icon('straighten', size='sm', color='slate-400')
        with ui.column().classes('gap-0 flex-1 min-w-0'):
            ui.label('Chunk size (words per shot)').classes('text-xs font-bold text-slate-700')
            helper = 'Higher numbers mean fewer images; lower numbers mean more images.'
            if affected:
                helper += (f' Changing it invalidates the shot plan and prompts for '
                           f'{affected} volume(s).')
            ui.label(helper).classes(
                'text-[9px] text-slate-500 leading-normal whitespace-normal')
        number_input = ui.number(
            value=state.playground_chunk_size, min=50, max=2000, step=50) \
            .classes('w-44 bg-white').props('outlined dense suffix="words"')
        number_input.on('blur', handle_chunk_size_blur)
        if disabled:
            number_input.disable()
        number_input.tooltip('Words grouped into each shot. Higher numbers make '
                             'larger shots and fewer images.')


def render_run_bar(project, ordered_books, rows_by_id, *, start_pipeline_cb,
                   stop_cb, refresh, progress):
    """Step 2: generate prompts — chunk size, scope, estimate and primary action.

    Prompts are the only pipeline stage, so the old one-stage checkbox is gone.
    Scope is the table's checkbox column; locked until every volume has a
    transcript. Volumes with stale or missing prompts are always picked up
    automatically, so re-running up-to-date work is handled by Rollback.
    """
    from services import pipeline_status

    if not progress.get("transcripts_ready", True):
        missing = progress.get("transcripts_missing") or []
        detail = ('Transcription in progress — prompts unlock once all transcripts are ready.'
                  if progress.get("transcribing")
                  else f"{len(missing)} volume(s) still need a transcript before prompts can run.")
        with ui.card().classes(_step_card_style("pending")):
            with ui.row().classes('w-full items-center gap-2 min-w-0 flex-wrap'):
                _step_badge("2", "pending")
                ui.icon('edit_note', size='sm', color='slate-400')
                ui.label('Generate prompts').classes(
                    'text-sm font-bold text-slate-500')
                ui.label(detail).classes(
                    'text-[10px] text-slate-400 min-w-0 whitespace-normal')
        return

    running = progress["prompts_running"]
    selected_ids = set(state.pipeline_selected_books or [])

    def clear_selection():
        state.pipeline_selected_books = []
        refresh()

    pool = ([b for b in ordered_books if b.id in selected_ids]
            if selected_ids else list(ordered_books))
    needed = [b for b in pool
              if pipeline_status.needs_work(rows_by_id[b.id], "prompts")]
    runnable = [b for b in needed
                if pipeline_status.can_run(rows_by_id[b.id], "prompts")]
    waiting = len(needed) - len(runnable)

    minutes = sum(pipeline_status.estimate_minutes(
        "prompts", rows_by_id[b.id]["words"]) for b in runnable)
    volume_count = len(runnable)
    resuming = any(
        (rows_by_id[b.id].get("prompts") or {}).get("state") == "partial"
        for b in runnable)

    def start_chosen():
        if not volume_count:
            ui.notify("Nothing in scope needs running.", type="info")
            return
        # The selection *is* the scope, so it is always passed explicitly when
        # non-empty; None means "the whole project".
        scope_ids = [b.id for b in pool] if selected_ids else None
        start_pipeline_cb(project.id, scope_ids, ["prompts"], False)

    all_ready = not progress["prompt_needing"]
    card_state = "active" if (running or not all_ready) else "done"
    badge_state = "done" if (all_ready and not running) else "active"

    with ui.card().classes(_step_card_style(card_state)):
        with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
            _step_badge("2", badge_state)
            ui.icon('edit_note', size='sm').classes(
                'text-emerald-600' if badge_state == 'done' else 'text-blue-600')
            ui.label('Generate prompts').classes('text-sm font-bold text-slate-800')
            if running:
                ui.spinner(size='sm', color='blue')
                # Bound rather than passed as text: the dashboard is only
                # rebuilt on discrete events, while this line changes many times
                # during a run. A binding costs one small websocket patch per
                # change - the prompt stage already writes one per saved row.
                ui.label().classes(
                    'text-[10px] font-semibold text-blue-700 animate-pulse '
                    'truncate min-w-0 max-w-[22rem]') \
                    .bind_text_from(state, 'pipeline_progress_line',
                                    backward=lambda v: v or 'Working...')
                ui.label().classes('flex-1 min-w-2')
                ui.button('Stop', icon='stop', on_click=lambda: stop_cb(project.id)) \
                    .classes('bg-rose-600 text-white text-xs font-bold px-4')
            elif all_ready:
                ui.label(f"Prompts ready for all {len(ordered_books)} volume(s).").classes(
                    'text-[10px] font-semibold text-emerald-700')
            else:
                ui.label(
                    f"{len(progress['prompt_needing'])} of {len(ordered_books)} "
                    "volume(s) need prompts"
                ).classes('text-[10px] text-slate-500')

        if running:
            pass
        elif not all_ready:
            with ui.row().classes('w-full items-center gap-3 flex-wrap min-w-0'):
                label = ('Resume' if resuming else 'Generate prompts')
                if volume_count:
                    label += (f" · {volume_count} volume"
                              f"{'s' if volume_count != 1 else ''} · {_fmt_minutes(minutes)}")
                button = ui.button(label, icon='play_arrow', on_click=start_chosen)
                button.classes(
                    'bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold px-3')
                if volume_count == 0:
                    button.disable()
                if waiting:
                    ui.label(
                        f"{waiting} volume(s) are waiting for a transcript."
                    ).classes('text-[9px] text-amber-600')
                elif volume_count == 0:
                    ui.label("Nothing in scope needs running.").classes(
                        'text-[9px] text-amber-600')

        # Options drawer: scope summary + chunk size. Hidden until opened so the
        # default path stays one primary button.
        with ui.expansion('Options', icon='tune').classes(
                'w-full text-[10px] text-slate-500').props('dense'):
            with ui.column().classes('w-full gap-2 pt-1'):
                with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
                    if selected_ids:
                        ui.label(
                            f"Scope: {len(selected_ids)} of {len(ordered_books)} "
                            "volumes selected"
                        ).classes('text-[10px] font-semibold text-blue-700')
                        ui.button('Clear', icon='close', on_click=clear_selection) \
                            .props('flat dense').classes('text-[10px] text-slate-500 -ml-1')
                    else:
                        ui.label(f"Scope: all {len(ordered_books)} volumes").classes(
                            'text-[10px] text-slate-600')
                    ui.label('Tick volumes in the table below to narrow the run.').classes(
                        'text-[9px] text-slate-400')
                render_chunk_size_control(project, ordered_books, refresh,
                                          disabled=running)

        if selected_ids and not volume_count and not running and all_ready:
            ui.label('The selected volumes have nothing outstanding.').classes(
                'text-[9px] text-amber-600')


def render_character_step(project, ordered_books, progress):
    """Step 3: character descriptions — a nudge, never a gate."""
    prompts_exist = progress["prompts_exist"]
    chars = progress["characters"]
    total, needs = chars["total"], chars["needs"]
    active_step = progress["active_step"]

    if not prompts_exist:
        with ui.card().classes(_step_card_style("pending")):
            with ui.row().classes('w-full items-center gap-2 min-w-0 flex-wrap'):
                _step_badge("3", "pending")
                ui.icon('face', size='sm', color='slate-400')
                ui.label('Character descriptions').classes(
                    'text-sm font-bold text-slate-500')
                ui.label('Unlocks after prompts are generated — bracketed character '
                         'tags are scanned automatically.').classes(
                    'text-[10px] text-slate-400 min-w-0 whitespace-normal')
        return

    if total == 0:
        with ui.card().classes(_step_card_style("pending")):
            with ui.row().classes('w-full items-center gap-2 min-w-0 flex-wrap'):
                _step_badge("3", "pending")
                ui.icon('face', size='sm', color='slate-500')
                ui.label('Character descriptions').classes(
                    'text-sm font-bold text-slate-700')
                ui.label('No bracketed character tags were found in your prompts.').classes(
                    'text-[10px] text-slate-500')
                ui.label().classes('flex-1 min-w-2')
                ui.button('Open Characters', icon='face', on_click=_open_characters_tab) \
                    .props('flat dense').classes('text-[10px] text-slate-500')
        return

    if needs > 0:
        is_active = (active_step == 3)
        with ui.card().classes(_step_card_style("active" if is_active else "pending")):
            with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
                _step_badge("3", "active" if is_active else "pending")
                ui.icon('face', size='sm').classes(
                    'text-blue-600' if is_active else 'text-slate-500')
                ui.label('Character descriptions').classes(
                    'text-sm font-bold text-slate-800')
                ui.label(f"{needs} of {total} characters need descriptions").classes(
                    'text-[10px] text-slate-500').tooltip(
                    'Counts characters with no extractable traits (or no sex) at '
                    'the current Fill Descriptions threshold.')
                ui.label().classes('flex-1 min-w-2')
                if is_active:
                    ui.button('Open Characters', icon='face',
                              on_click=_open_characters_tab) \
                        .classes('bg-blue-600 hover:bg-blue-700 text-white '
                                 'text-xs font-bold px-3')
                else:
                    ui.button('Open Characters', icon='face',
                              on_click=_open_characters_tab) \
                        .props('outline').classes('text-xs font-semibold px-3')
            ui.label('Descriptions keep faces, builds and clothing consistent across '
                     'images. They are optional — you can still render with '
                     'placeholder looks.').classes(
                'text-[10px] text-slate-500 leading-normal')
    else:
        with ui.card().classes(_step_card_style("done")):
            with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
                _step_badge("3", "done")
                ui.icon('face', size='sm', color='emerald-600')
                ui.label('Character descriptions').classes(
                    'text-sm font-bold text-slate-800')
                ui.label(f"All {total} characters have descriptions.").classes(
                    'text-[10px] font-semibold text-emerald-700')
                ui.label().classes('flex-1 min-w-2')
                ui.button('Open Characters', icon='face', on_click=_open_characters_tab) \
                    .props('flat dense').classes('text-[10px] text-slate-500')


def render_pipeline_settings(project, ordered_books, refresh):
    """Overrides: the shot planner and per-volume shot modes."""
    from services import prompt_library as _pl

    shot_mode_options = {
        "auto": "Plan shots (auto)",
        "wide": "All WIDE",
        "character": "All CHARACTER",
        "insert": "All INSERT",
        "off": "Custom single prompt",
    }

    def handle_default_shot_mode(val: str):
        _pl.set_default_shot_mode(val)
        ui.notify(f"Shot Planner: {shot_mode_options.get(val, val)}", type="info")

    def handle_book_shot_mode(book_name: str, val: str):
        if not val:
            _pl.clear_shot_mode(project.name, book_name)
            ui.notify(f"{book_name}: inherits the project default", type="info")
        else:
            _pl.set_shot_mode(project.name, book_name, val)
            ui.notify(f"{book_name}: {shot_mode_options.get(val, val)}", type="info")

    with ui.expansion('Overrides').classes('w-full border rounded bg-white text-xs'):
        with ui.column().classes('w-full p-3 gap-3'):
            with ui.row().classes('w-full items-center gap-3'):
                ui.icon('movie_filter', size='sm', color='slate-400')
                with ui.column().classes('gap-0 flex-1'):
                    ui.label('Shot Planner').classes('text-xs font-bold text-slate-700')
                    ui.label('How each shot chooses its prompt. The prompts themselves are '
                             'edited in the Prompt-Gen Playground.').classes(
                        'text-[9px] text-slate-500')
                ui.select(shot_mode_options, value=_pl.get_default_shot_mode(),
                          on_change=lambda e: handle_default_shot_mode(e.value)) \
                    .classes('w-56 bg-white').props('outlined dense')

            with ui.expansion('Per-volume shot modes').classes(
                    'w-full border rounded bg-slate-50 text-xs').props('dense'):
                for b in ordered_books:
                    override = _pl.get_shot_mode_override(project.name, b.name)
                    with ui.row().classes('w-full items-center gap-3 px-2 py-1'):
                        ui.label(b.name).classes('text-[11px] flex-1 truncate')
                        ui.select({"": "Inherit project default", **shot_mode_options},
                                  value=override or "",
                                  on_change=lambda e, bn=b.name:
                                      handle_book_shot_mode(bn, e.value)) \
                            .classes('w-60').props('dense outlined')


def render_dashboard_view(project, books, *, start_transcribe_cb, stop_cb,
                          start_analysis_cb, start_pipeline_cb, start_image_gen_cb):
    """The Dashboard tab: the four stepped actions, volume table, and overrides."""
    from services import pipeline_status
    from services.character_manager import ensure_book_orders

    ensure_book_orders(project.id)

    output_base = Path(get_setting("output_dir", "./output")).resolve()
    ordered_books = sorted(
        books,
        key=lambda b: (b.book_order if b.book_order is not None else 10 ** 6, b.name))

    def build_rows():
        rows_by_id, dirs_by_id = {}, {}
        for b in ordered_books:
            b_dir = output_base / project.name / b.name
            dirs_by_id[b.id] = b_dir
            rows_by_id[b.id] = pipeline_status.snapshot(
                b_dir,
                chunk_words=state.playground_chunk_size,
                expected_prompts=getattr(b, "total_images", 0) or 0,
            )
        return rows_by_id, dirs_by_id

    @ui.refreshable
    def dashboard_body():
        rows_by_id, dirs_by_id = build_rows()
        progress = _dashboard_progress(project, ordered_books, rows_by_id)

        total_words = sum(rows_by_id[b.id]["words"] for b in ordered_books)
        # Same sum the prompt button promises: for every volume that still needs it.
        outstanding = sum(
            pipeline_status.estimate_minutes("prompts", rows_by_id[b.id]["words"])
            for b in ordered_books
            if pipeline_status.needs_work(rows_by_id[b.id], "prompts"))

        active_step = progress["active_step"]
        chars = progress["characters"]
        images_left = max(0, progress["images_expected"] - progress["images_done"])
        if active_step == 1:
            if progress["transcribing"]:
                summary_line = "Transcription in progress..."
            else:
                summary_line = (f"{len(progress['transcripts_missing'])} of "
                                f"{len(ordered_books)} volumes need transcripts")
        elif outstanding:
            summary_line = f"{_fmt_minutes(outstanding)} of prompt work outstanding"
        elif active_step == 3:
            summary_line = f"{chars['needs']} of {chars['total']} characters need descriptions"
        elif active_step == 4 and images_left:
            summary_line = f"{images_left} image{'s' if images_left != 1 else ''} left to render"
        else:
            summary_line = "Everything is generated."

        with ui.row().classes('w-full items-center gap-3 flex-wrap min-w-0'):
            with ui.column().classes('gap-0 flex-1 min-w-0'):
                ui.label(f'{len(ordered_books)} volumes · {total_words:,} words').classes(
                    'text-sm font-bold text-slate-800')
                ui.label(summary_line).classes(
                    'text-[10px] ' + ('text-amber-600 font-semibold'
                                      if active_step is not None
                                      else 'text-emerald-600'))

        render_transcript_approval_banner(project, ordered_books, output_base,
                                          dashboard_body.refresh)

        # Progressive steps sit above the table: the actions must be visible
        # without scrolling past a long series. Only the active step carries a
        # primary button; later steps unlock as prerequisites appear.
        render_transcription_step_view(project, ordered_books, start_transcribe_cb,
                                       stop_cb, progress=progress)
        render_run_bar(project, ordered_books, rows_by_id,
                       start_pipeline_cb=start_pipeline_cb, stop_cb=stop_cb,
                       refresh=dashboard_body.refresh, progress=progress)
        render_character_step(project, ordered_books, progress)
        render_image_gen_step_view(project, ordered_books, start_image_gen_cb,
                                   stop_cb, progress=progress)

        render_pipeline_table(project, ordered_books, rows_by_id, dirs_by_id,
                              start_pipeline_cb=start_pipeline_cb,
                              start_analysis_cb=start_analysis_cb,
                              refresh=dashboard_body.refresh)

        render_pipeline_settings(project, ordered_books, dashboard_body.refresh)

    dashboard_body()


def render_image_gen_step_view(project, books, start_image_gen_cb, stop_transcribe_cb,
                               progress=None):
    """Step 4: render images — gated on prompts, with style, render and stop."""
    progress = progress or {}
    prompts_exist = progress.get("prompts_exist", False)
    images_done = progress.get("images_done", 0)
    images_expected = progress.get("images_expected", 0)
    images_running = bool(progress.get("images_running", False)
                          or state.project_status == "Rendering Images")
    active_step = progress.get("active_step")
    chars = progress.get("characters") or {"total": 0, "needs": 0, "described": 0}
    images_left = max(0, images_expected - images_done)
    images_complete = images_expected > 0 and images_left == 0

    if not prompts_exist:
        with ui.card().classes(_step_card_style("pending")):
            with ui.row().classes('w-full items-center gap-2 min-w-0 flex-wrap'):
                _step_badge("4", "pending")
                ui.icon('image', size='sm', color='slate-400')
                ui.label('Render images').classes('text-sm font-bold text-slate-500')
                ui.label('Generate prompts first — rendering unlocks once at least '
                         'one volume has prompts.').classes(
                    'text-[10px] text-slate-400 min-w-0 whitespace-normal')
        return

    if images_running or active_step == 4:
        card_state, badge_state = "active", "active"
    elif images_complete:
        card_state, badge_state = "done", "done"
    else:
        card_state, badge_state = "pending", "pending"

    with ui.card().classes(_step_card_style(card_state)):
        with ui.row().classes('w-full items-center gap-2 flex-wrap min-w-0'):
            _step_badge("4", badge_state)
            ui.icon('image', size='sm').classes(
                'text-amber-500' if badge_state != 'pending' else 'text-slate-500')
            ui.label('Render images').classes('text-sm font-bold text-slate-800')
            if images_running:
                ui.spinner(size='sm', color='amber')
                ui.label('Rendering images in background...').classes(
                    'text-[10px] font-semibold text-amber-700 animate-pulse')
            elif images_complete:
                ui.label(f"All {images_expected} images rendered.").classes(
                    'text-[10px] font-semibold text-emerald-700')
            elif images_expected:
                ui.label(f"{images_done} of {images_expected} images rendered").classes(
                    'text-[10px] text-slate-500')
            else:
                ui.label('Batch prompts ready.').classes('text-[10px] text-slate-500')

        # Style preset row - opens the same visual StyleChooserModal as before.
        with ui.row().classes(
                'w-full items-center gap-3 bg-slate-50 p-2 rounded-lg border min-w-0'):
            ui.icon('brush', size='sm', color='slate-500')
            with ui.column().classes('gap-0 flex-1 min-w-0'):
                ui.label('Visual Style Preset').classes('text-xs font-bold text-slate-700')
                ui.label('Controls prompt prefixes and generation workflows.').classes(
                    'text-[9px] text-slate-500')
            with ui.row().classes('items-center gap-2 shrink-0'):
                ui.label().classes(
                    'text-[10px] font-bold text-blue-600 bg-white border px-2 py-1 '
                    'rounded truncate max-w-[12rem]'
                ).bind_text_from(state, 'style_selected_preset')
                ui.button('Choose Style', icon='search',
                          on_click=lambda: open_style_chooser_modal_globally()) \
                    .classes('bg-slate-700 text-white text-xs h-8 font-semibold')

        # Non-blocking warning about characters still missing descriptions.
        if not images_running and chars.get("total", 0) > 0 and chars.get("needs", 0) > 0:
            with ui.row().classes(
                    'w-full items-center gap-2 bg-amber-50 p-2 rounded-lg '
                    'border border-amber-200 min-w-0 flex-wrap'):
                ui.icon('warning', size='16px').classes('text-amber-600 shrink-0')
                ui.label(
                    f"{chars['needs']} character(s) have no description yet — they "
                    "will render with placeholder looks."
                ).classes('text-[10px] text-amber-800 flex-1 min-w-0 whitespace-normal')
                ui.button('Open Characters', icon='face', on_click=_open_characters_tab) \
                    .props('flat dense').classes('text-[10px] font-semibold text-amber-800')

        with ui.row().classes(
                'w-full justify-between items-center gap-3 flex-wrap min-w-0'):
            if images_running:
                ui.label(
                    f"{images_left} image(s) still to render." if images_left
                    else 'Finishing render batch...'
                ).classes('text-[10px] text-slate-500')
                ui.button('Stop Rendering', icon='stop', color='red',
                          on_click=lambda: stop_transcribe_cb(project.id)) \
                    .classes('px-4 font-semibold text-xs')
            elif images_complete:
                ui.label('Nothing left to render for the current prompts.').classes(
                    'text-[10px] text-emerald-700 font-semibold')
            else:
                ui.label(
                    f"{images_left} image(s) left to render." if images_expected
                    else 'Batch prompts ready. Initiates automated image renderings.'
                ).classes('text-[10px] text-slate-500')
                render_btn = ui.button(
                    'Render Images' if active_step == 4 else 'Render anyway',
                    icon='play_circle_filled',
                    on_click=lambda: start_image_gen_cb(project.id) if start_image_gen_cb else None,
                )
                if active_step == 4:
                    render_btn.classes(
                        'bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs px-5')
                else:
                    render_btn.props('outline').classes(
                        'text-xs font-semibold px-4').tooltip(
                        'Render now; characters without descriptions use placeholder looks.')


def render_source_text_tab(project, books):
    """Optional repair step: match volumes to EPUB source files and rewrite
    their transcripts from the clean book text (timings carried across)."""
    from services import source_text as st

    book_names = [b.name for b in books]

    def resolved_pairs():
        resolved = st.resolve_project_sources(project.name, book_names)
        return [(n, str(info["chosen"])) for n, info in resolved.items() if info["chosen"]]

    def unaligned_books():
        return [b.name for b in books
                if not st.is_cleaned(project.name, b.name)
                and (st.book_dir(project.name, b.name) / "transcript.txt").exists()]

    # --- dialogs are declared once per render (project convention) ---
    # Progress lives in ui.state so a run survives a panel re-render.
    with ui.dialog().props('persistent') as cleanup_dialog, \
            ui.card().classes('w-full max-w-2xl p-6 rounded-xl gap-3'):

        async def start_cleanup():
            pairs = resolved_pairs()
            if not pairs:
                ui.notify('Nothing to clean - no source files matched.', type='info')
                return
            apply_corrections = getattr(state, 'spellfix_from_corrections', True)
            state.cleanup_progress.update(
                phase="running", current="", summary="",
                rows=[{"book": n, "kind": "align", "status": "pending", "detail": ""}
                      for n, _ in pairs],
            )
            _refresh_cleanup_progress()

            def row_for(book_name):
                return next(r for r in state.cleanup_progress["rows"] if r["book"] == book_name)

            state.add_console_log(f'[Align] Cleaning {len(pairs)} transcript(s) in "{project.name}"...')
            failures = 0
            for name, epub in pairs:
                row = row_for(name)
                row.update(status="working", detail=f"aligning against {Path(epub).name}")
                state.cleanup_progress["current"] = name
                _refresh_cleanup_progress()
                state.add_console_log(f'[Align] {name}: aligning against {Path(epub).name}')
                try:
                    stats = await asyncio.to_thread(st.clean_book, project.name, name, epub)
                    row.update(status="done", detail=(
                        f"{stats['emitted_words']:,} words · "
                        f"{stats['safe_corrections']:,} corrections · "
                        f"{stats['timing_chunks']:,} chunks"))
                    state.add_console_log(f"[Align] {name}: {row['detail']}")
                    for warning in stats.get('warnings', []):
                        state.add_console_log(f'[Align] {name}: WARNING {warning}')
                except Exception as ex:
                    row.update(status="error", detail=str(ex))
                    failures += 1
                    state.add_console_log(f'[Align] {name} FAILED: {ex}')
                _refresh_cleanup_progress()

            # Volumes with no source: repair their spelling from the corrections
            # learned above (and from any previous runs).
            if apply_corrections:
                from services import corrections as corr
                remaining = corr.books_without_source(project.name, book_names)
                if remaining:
                    state.cleanup_progress["rows"].extend(
                        {"book": n, "kind": "corrections", "status": "pending", "detail": ""}
                        for n in remaining)
                    _refresh_cleanup_progress()
                    vocab = await asyncio.to_thread(corr.project_clean_vocab, project.name, book_names)
                    agg = await asyncio.to_thread(
                        corr.aggregate_corrections, project.name, book_names, 2, True, vocab)
                    mapping = {a['wrong']: a['right'] for a in agg}
                    state.add_console_log(
                        f'[Spellfix] Applying {len(mapping)} learned corrections to '
                        f'{len(remaining)} volume(s) without a source...')
                    for name in remaining:
                        row = row_for(name)
                        row.update(status="working", detail=f"{len(mapping):,} learned corrections")
                        state.cleanup_progress["current"] = name
                        _refresh_cleanup_progress()
                        try:
                            stats = await asyncio.to_thread(
                                corr.apply_to_book, project.name, name, mapping, False)
                            row.update(status="done", detail=f"{stats['hits']:,} corrections applied")
                            state.add_console_log(f"[Spellfix] {name}: {stats['hits']} corrections")
                        except Exception as ex:
                            row.update(status="error", detail=str(ex))
                            failures += 1
                            state.add_console_log(f'[Spellfix] {name} FAILED: {ex}')
                        _refresh_cleanup_progress()

            succeeded = sum(1 for r in state.cleanup_progress["rows"] if r["status"] == "done")
            state.cleanup_progress.update(
                phase="done", current="",
                summary=f"{succeeded} succeeded, {failures} failed")
            _refresh_cleanup_progress()
            try:
                ui.notify(f'Cleanup finished - {state.cleanup_progress["summary"]}',
                          type='positive' if not failures else 'warning')
            except RuntimeError:
                pass

        @ui.refreshable
        def render_dialog():
            if state.cleanup_progress["phase"] == "confirm":
                ui.label('Confirm Transcript Cleanup').classes('text-lg font-bold text-slate-800')
                ui.label(
                    "Each volume below has its transcript.txt replaced with the book's own text "
                    "(spelling, punctuation and quotes corrected) and transcript_timing.json rebuilt "
                    "so quote timestamps keep working. The current ASR text and timings are backed up "
                    "first, so this can be reverted."
                ).classes('text-xs text-slate-500 leading-relaxed')

                with ui.column().classes('w-full gap-1 max-h-72 overflow-y-auto border rounded-lg p-3 bg-slate-50'):
                    pairs = resolved_pairs()
                    matched_names = {name for name, _ in pairs}
                    if not pairs:
                        ui.label('No volumes are matched to a source file.').classes('text-xs text-slate-500 italic')
                    for name, epub in pairs:
                        with ui.row().classes('w-full items-center gap-2'):
                            ui.icon('menu_book', size='16px', color='teal-500')
                            ui.label(name).classes('text-[11px] font-semibold text-slate-700 flex-1 truncate')
                            ui.label(Path(epub).name).classes('text-[10px] text-slate-500 truncate max-w-[45%]')
                    if getattr(state, 'spellfix_from_corrections', True):
                        remaining = [n for n in unaligned_books() if n not in matched_names]
                        if remaining:
                            ui.separator()
                            ui.label('Without a source - repaired from learned corrections').classes(
                                'text-[10px] font-bold text-slate-500 uppercase pt-1')
                            for name in remaining:
                                with ui.row().classes('w-full items-center gap-2'):
                                    ui.icon('spellcheck', size='16px', color='amber-500')
                                    ui.label(name).classes('text-[11px] text-slate-600 flex-1 truncate')

                with ui.row().classes('w-full justify-end gap-2 mt-1'):
                    ui.button('Cancel', on_click=cleanup_dialog.close).props('flat').classes('text-xs text-slate-600')
                    ui.button('Clean Up', icon='auto_fix_high', on_click=start_cleanup) \
                        .classes('bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs px-4')
                return

            # Running / finished view.
            rows = state.cleanup_progress["rows"]
            total = len(rows)
            finished = sum(1 for r in rows if r["status"] in ("done", "error"))
            running = state.cleanup_progress["phase"] == "running"
            ui.label('Cleaning Transcripts' if running else 'Cleanup Complete') \
                .classes('text-lg font-bold text-slate-800')
            headline = state.cleanup_progress["current"] if running else state.cleanup_progress["summary"]
            ui.label(f'{finished} of {total}  ·  {headline}').classes('text-xs text-slate-500')
            ui.linear_progress(value=(finished / total) if total else 0.0, show_value=False) \
                .classes('w-full')

            icon_for = {
                "pending": ("radio_button_unchecked", "slate-300"),
                "working": ("autorenew", "blue-500"),
                "done": ("check_circle", "emerald-500"),
                "error": ("error", "red-500"),
            }
            with ui.column().classes('w-full gap-1 max-h-72 overflow-y-auto border rounded-lg p-3 bg-slate-50'):
                for row in rows:
                    icon, color = icon_for.get(row["status"], ("circle", "slate-400"))
                    with ui.row().classes('w-full items-start gap-2 flex-nowrap'):
                        ui.icon(icon, size='16px', color=color).classes('mt-0.5')
                        with ui.column().classes('gap-0 flex-1 min-w-0'):
                            ui.label(row["book"]).classes('text-[11px] font-semibold text-slate-700 truncate')
                            if row["detail"]:
                                ui.label(row["detail"]).classes('text-[10px] text-slate-500 truncate')

            with ui.row().classes('w-full justify-end gap-2 mt-1'):
                close_btn = ui.button('Close', icon='done',
                                      on_click=lambda: (cleanup_dialog.close(), panel.refresh())) \
                    .classes('bg-slate-700 hover:bg-slate-800 text-white text-xs px-4')
                if running:
                    close_btn.disable()

        render_dialog()

    # Let the running cleanup task refresh whichever dialog is currently mounted,
    # and bring the progress view back if a run was already in flight.
    state.cleanup_refresh = render_dialog.refresh
    if state.cleanup_progress.get("phase") == "running":
        cleanup_dialog.open()

    @ui.refreshable
    def panel():
        cfg = st.load_source_config(project.name)
        dirs = cfg.get('epub_dirs', [])
        resolved = st.resolve_project_sources(project.name, book_names)
        matched = sum(1 for info in resolved.values() if info['chosen'])
        cleaned = sum(1 for n in book_names if st.is_cleaned(project.name, n))
        matched_names = {n for n, info in resolved.items() if info['chosen']}
        no_source_books = [n for n in unaligned_books() if n not in matched_names]

        with ui.card().classes('w-full border p-5 shadow-sm bg-white gap-3'):
            with ui.row().classes('items-center gap-2'):
                ui.icon('menu_book', size='sm', color='teal-500')
                ui.label('Source Text (EPUB) Cleanup').classes('text-sm font-bold text-slate-800')
                ui.badge(f'{matched}/{len(book_names)} matched', color='teal' if matched else 'slate').classes('text-[10px]')
                if cleaned:
                    ui.badge(f'{cleaned} cleaned', color='emerald').classes('text-[10px]')

            ui.label(
                'Optional. Point this project at a folder of EPUBs to replace the Parakeet transcripts '
                'with the publisher text. Word timings are carried across, so quote timestamps keep '
                'working, and volumes without a source file are simply skipped.'
            ).classes('text-xs text-slate-500 leading-normal')

            with ui.row().classes('w-full items-center gap-2'):
                folder_input = ui.input(placeholder=r'e.g. G:\Books\My Series\ePubs') \
                    .classes('flex-1 bg-white').props('outlined dense')

                def add_folder():
                    val = (folder_input.value or '').strip().strip('"')
                    if not val or not Path(val).is_dir():
                        ui.notify('Folder not found. Paste an existing folder path.', type='negative')
                        return
                    if st.add_epub_dir(project.name, val):
                        folder_input.value = ''
                        ui.notify('Source folder added.', type='positive')
                        panel.refresh()
                    else:
                        ui.notify('That folder is already listed.', type='info')

                ui.button('Add Folder', icon='create_new_folder', on_click=add_folder) \
                    .classes('bg-slate-700 hover:bg-slate-800 text-white text-xs h-9 font-semibold')

            if not dirs:
                with ui.row().classes('w-full items-center gap-2 bg-slate-50 border border-dashed rounded-lg p-3'):
                    ui.icon('info', size='16px', color='slate-400')
                    ui.label('No source folders configured. Add one above to scan for EPUBs.').classes('text-[11px] text-slate-500')

            for directory in dirs:
                with ui.row().classes('w-full items-center gap-2 bg-slate-50 border rounded-lg px-3 py-1'):
                    ui.icon('folder', size='16px', color='amber-500')
                    ui.label(directory).classes('text-[11px] text-slate-600 flex-1 truncate')
                    ui.button(icon='close',
                              on_click=lambda _, d=directory: (st.remove_epub_dir(project.name, d), panel.refresh())) \
                        .props('flat dense round size=sm').classes('text-slate-400')

            if dirs:
                with ui.column().classes('w-full gap-0 mt-1'):
                    for b in books:
                        info = resolved.get(b.name, {})
                        candidates = info.get('candidates', [])
                        chosen = info.get('chosen')
                        with ui.row().classes('w-full items-center gap-2 border-b border-slate-100 py-1'):
                            ui.label(b.name).classes('text-[11px] font-semibold text-slate-700 w-52 truncate')
                            if st.is_cleaned(project.name, b.name):
                                ui.badge('cleaned', color='emerald').classes('text-[9px]')
                            if chosen is None:
                                ui.label('no source found').classes('text-[10px] text-slate-400 italic flex-1')
                            elif len(candidates) > 1:
                                def on_pick(e, book=b.name):
                                    st.set_attachment(project.name, book, e.value)
                                    panel.refresh()
                                ui.select(options={str(p): Path(p).name for p, _ in candidates},
                                          value=str(chosen), on_change=on_pick) \
                                    .classes('flex-1').props('dense outlined')
                                ui.badge(f'{len(candidates)} options', color='amber').classes('text-[9px]')
                            else:
                                ui.label(Path(chosen).name).classes('text-[10px] text-slate-500 flex-1 truncate')
                            if st.can_revert(project.name, b.name):
                                def do_revert(name=b.name):
                                    if st.revert_book(project.name, name):
                                        ui.notify(f'{name}: restored the ASR transcript.', type='info')
                                        panel.refresh()
                                ui.button(icon='undo', on_click=do_revert) \
                                    .props('flat dense round size=sm').classes('text-slate-400')

            with ui.row().classes('w-full justify-between items-center mt-2 pt-2 border-t border-slate-100'):
                ui.label(f'{matched} volume(s) ready to clean.' if matched else 'No volumes matched yet.'
                         ).classes('text-xs font-semibold text-slate-400')

                def open_confirm():
                    if state.cleanup_progress.get("phase") != "running":
                        state.cleanup_progress.update(phase="confirm", current="", rows=[], summary="")
                    # Dialog content renders lazily; open it before refreshing
                    # its body (same order as style_playground.py).
                    cleanup_dialog.open()
                    _refresh_cleanup_progress()

                with ui.row().classes('items-center gap-3'):
                    # Only meaningful once the project has at least one source
                    # (otherwise there are no corrections to learn from).
                    if matched and no_source_books:
                        ui.checkbox(
                            f'Also fix {len(no_source_books)} volume(s) without a source, '
                            'using learned corrections',
                            value=state.spellfix_from_corrections,
                            on_change=lambda e: setattr(state, 'spellfix_from_corrections', e.value),
                        ).classes('text-[11px] text-slate-600').props('dense')

                    clean_btn = ui.button('Clean Up Transcripts', icon='auto_fix_high', on_click=open_confirm) \
                        .classes('bg-emerald-600 hover:bg-emerald-700 text-white font-bold text-xs px-5')
                    if not matched or state.cleanup_progress.get("phase") == "running":
                        clean_btn.disable()

    panel()


def open_large_image(img_base64: str, title: str):
    """Opens a modal popup dialog displaying the full-size rendered image using stable global references."""
    state.preview_image_title = title
    state.preview_image_src = img_base64
    if hasattr(state, 'global_preview_dialog') and state.global_preview_dialog:
        state.global_preview_dialog.open()


@ui.refreshable
def render_recent_images_feed():
    """Renders a real-time horizontal strip of the 5 most recent generated images."""
    with ui.card().classes('w-full border p-5 shadow-sm bg-white mt-4 gap-3'):
        with ui.row().classes('items-center gap-2'):
            ui.icon('photo_library', size='sm', color='blue-500')
            ui.label('Live Rendered Images Feed (Most Recent)').classes('text-sm font-bold text-slate-800')
            
        if not state.recent_rendered_images:
            with ui.column().classes('w-full items-center justify-center p-6 bg-slate-50 border border-dashed rounded-lg text-slate-400'):
                ui.icon('image', size='md', color='slate-300')
                ui.label('Images will stream here in real-time as they are completed by ComfyUI...').classes('text-xs text-center')
        else:
            with ui.row().classes('w-full gap-4 items-start overflow-x-auto pb-2 flex-nowrap'):
                for item in reversed(state.recent_rendered_images):
                    with ui.card().classes('w-44 border p-2 rounded-lg shadow-xs bg-slate-50 flex-shrink-0 cursor-pointer') \
                            .on('click', lambda _, img=item['base64'], title=f"Ch {item['chapter']}, Scene {item['shot']}": open_large_image(img, title)):
                        ui.image(item['base64']).classes('w-full h-28 rounded object-cover border')
                        with ui.column().classes('gap-0 mt-1'):
                            ui.label(f"Ch {item['chapter']}, Scene {item['shot']}").classes('text-[10px] font-bold text-slate-700')
                            ui.label(item['prompt'][:40] + "...").classes('text-[8px] text-slate-500 leading-tight')

    state.recent_images_refresh = render_recent_images_feed.refresh


@ui.refreshable
def render_recent_prompts_feed():
    """Renders the last 5 generated prompts dynamically in-place during pipeline execution."""
    with ui.card().classes('w-full border p-5 shadow-sm bg-white mt-4 gap-3'):
        with ui.row().classes('items-center gap-2'):
            ui.icon('auto_awesome', size='sm', color='blue-500')
            ui.label('Live Prompt Generation Feed (Most Recent)').classes('text-sm font-bold text-slate-800')
            
        if state.project_status in ("Imported", "Transcribing"):
            with ui.column().classes('w-full items-center justify-center p-6 bg-slate-50 border border-dashed rounded-lg text-slate-400'):
                ui.icon('lock', size='md', color='slate-300')
                ui.label('Feed is currently locked. Complete transcription to unlock prompt generation.').classes('text-xs text-center')
        elif not state.recent_prompts:
            with ui.column().classes('w-full items-center justify-center p-6 bg-slate-50 border border-dashed rounded-lg text-slate-400'):
                ui.icon('science', size='md', color='slate-300')
                ui.label('Feed is currently empty. Start prompt generation to stream live prompts here...').classes('text-xs text-center')
        else:
            from services.prompt_engine import is_unusable_prompt
            with ui.column().classes('w-full gap-2'):
                for item in reversed(state.recent_prompts):
                    is_refusal = (item["status"] in ("refusal", "declined")
                                  or is_unusable_prompt(item.get("prompt", "")))
                    bg_color = "bg-red-50/40 border-red-100" if is_refusal else "bg-slate-50/50 border-slate-100"
                    badge_label = "Refused" if is_refusal else "Success"
                    badge_color = "rose" if is_refusal else "emerald"
                    
                    with ui.card().classes(f'w-full border p-3 rounded-lg shadow-xs {bg_color}'):
                        with ui.row().classes('w-full justify-between items-center'):
                            ui.label(f"{item['book']} — Ch {item['chapter']}, Scene {item['shot']}").classes('text-[10px] font-bold text-slate-500 uppercase')
                            ui.badge(badge_label, color=badge_color).classes('text-[9px]')
                        ui.label(f'Quote: "{item["quote"][:220]}..."' if len(item["quote"]) > 220 else f'Quote: "{item["quote"]}"').classes('text-xs italic text-slate-600 leading-normal')
                        ui.label(f'Prompt: {item["prompt"]}').classes('text-xs font-semibold text-blue-700 leading-normal')

    state.recent_prompts_refresh = render_recent_prompts_feed.refresh


def render_project_tabs(
    project: Project, 
    books: list, 
    start_transcribe_cb, 
    stop_transcribe_cb,
    start_prompt_gen_cb=None,
    start_image_gen_cb=None,
    save_project_settings_cb=None,
    start_analysis_cb=None,
    start_pipeline_cb=None
):
    # Safeguard selected template checks
    available_templates = list_stored_templates()
    if not state.playground_selected_template or state.playground_selected_template not in available_templates:
        state.playground_selected_template = "default"
    
    if not state.playground_template:
        state.playground_template = load_template_by_name(state.playground_selected_template)

    book_names = [b.name for b in books]
    if books and (not state.playground_book_selection or state.playground_book_selection not in book_names):
        state.playground_book_selection = books[0].name

    with ui.dialog() as global_preview_dialog:
        with ui.card().classes('w-full max-w-3xl p-4 items-center bg-white rounded-xl shadow-lg'):
            ui.label().classes('text-sm font-bold text-slate-800 mb-3 uppercase tracking-wider').bind_text_from(state, 'preview_image_title')
            ui.image().props('fit=contain').classes('w-full rounded-lg max-h-[70vh] cursor-zoom-out bg-slate-50/30').bind_source_from(state, 'preview_image_src').on('click', global_preview_dialog.close)
            with ui.row().classes('w-full justify-end mt-3'):
                ui.button('Close', on_click=global_preview_dialog.close).classes('bg-slate-700 hover:bg-slate-800 text-white text-xs')

    state.global_preview_dialog = global_preview_dialog

    # One reusable first-run guide modal for all project tabs (opened from the
    # Guide button beside the tab bar, or automatically on first visit).
    tab_guide = TabGuideDialog()

    # Reusable Rollback Configuration Radio Modal
    # --- Stage-scoped re-run -------------------------------------------------
    # Separate from the rollback dialog below: rollback archives files to force a
    # rebuild, while this re-runs *named stages* and reuses every artifact that is
    # still current. The two coexist because re-importing a transcript or
    # re-rendering images is not an analysis stage.
    #
    # The button lives in the dashboard table, which runs inside a @ui.refreshable,
    # so the dialog cannot be built there (it would be rebuilt on every refresh).
    # It is built once here and driven through module state.
    global _rerun_dialog, _rerun_body, _rerun_checks, _rerun_start_cb, _rerun_project_id
    _rerun_start_cb = start_analysis_cb
    _rerun_project_id = project.id
    _rerun_checks = {}

    with ui.dialog() as _rerun_dialog, ui.card().classes('w-full max-w-md p-6 rounded-xl gap-3'):
        ui.label('Re-run selected stages').classes('text-lg font-bold text-slate-800')
        ui.label('Only the stages you pick make model calls. Everything else is '
                 'reused from disk.').classes('text-xs text-slate-500 leading-normal')
        _rerun_body = ui.column().classes('w-full gap-1')
        with ui.row().classes('w-full justify-end gap-3 mt-2'):
            ui.button('Cancel', on_click=_rerun_dialog.close)\
                .props('flat color=slate').classes('text-xs font-semibold')
            ui.button('Re-run', on_click=confirm_stage_rerun)\
                .classes('bg-blue-600 hover:bg-blue-700 text-white text-xs font-bold')

    with ui.dialog() as rollback_dialog, ui.card().classes('w-full max-w-md p-6 rounded-xl gap-4'):
        ui.label('Confirm State Rollback').classes('text-lg font-bold text-slate-800')
        ui.label('Select how far back you want to roll this project. Your existing files will be safely archived on disk.').classes('text-xs text-slate-500 leading-normal')
        
        rollback_choice = ui.radio({
            'images': 'Archive Images and regenerate images (Archives images only)',
            'prompts': 'Archive prompts and regenerate prompts (Includes images and the shot plan)',
            'transcripts': 'Archive transcripts and re-transcribe audio (Includes prompts, images and the shot plan)'
        }, value='images').classes('text-xs w-full gap-2 p-2 border rounded bg-slate-50/50')
        
        async def confirm_action():
            choice = rollback_choice.value
            ui.notify("Executing rollback and archiving files...", type="info")
            await asyncio.to_thread(execute_project_rollback_io, project.id, choice)
            await asyncio.to_thread(rescan_project_database_state, project.id, True)
            
            render_active_panel.refresh()
            if hasattr(state, 'active_header_refresh') and state.active_header_refresh:
                state.active_header_refresh()
            if hasattr(state, 'action_buttons_refresh') and state.action_buttons_refresh:
                state.action_buttons_refresh()
            rollback_dialog.close()
            ui.notify("Project rolled back successfully!", type="positive")
            
        with ui.row().classes('w-full justify-end gap-3 mt-2'):
            ui.button('Cancel', on_click=rollback_dialog.close).props('flat color=slate').classes('text-xs font-semibold')
            ui.button('Confirm & Rollback', on_click=confirm_action, color='red').classes('text-xs font-bold text-white')

    # Reusable Delete Confirmation Modal
    with ui.dialog() as delete_dialog, ui.card().classes('w-full max-w-md p-6 rounded-xl gap-4'):
        ui.label('Delete Project?').classes('text-lg font-bold text-rose-800')
        ui.label('Warning: This action is permanent!').classes('text-xs font-bold text-slate-700')
        ui.label('This will completely delete the project from the database, along with all of its volumes, transcripts, prompts, and generated images on disk.').classes('text-xs text-slate-500 leading-normal')
        
        async def confirm_delete():
            ui.notify("Deleting project and wiping files...", type="info")
            success = await asyncio.to_thread(execute_project_delete_io, project.id)
            if success:
                ui.notify("Project deleted successfully!", type="positive")
                # Clean exit state to portal
                state.active_project_id = None
                state.active_book_id = None
                state.active_tool = None
                state.active_log_widget = None
                
                from ui.pages import main_layout_ref
                if main_layout_ref:
                    main_layout_ref.refresh()
                if hasattr(state, 'active_header_refresh') and state.active_header_refresh:
                    state.active_header_refresh()
            else:
                ui.notify("Error deleting project. Check the process logs.", type="negative")
            delete_dialog.close()
            
        with ui.row().classes('w-full justify-end gap-3 mt-2'):
            ui.button('Cancel', on_click=delete_dialog.close).props('flat color=slate').classes('text-xs font-semibold')
            ui.button('Confirm & Delete', on_click=confirm_delete, color='red').classes('text-xs font-bold text-white')

    # Workspace Navigation Layout with Folder, Rollback, and Delete Shortcuts
    with ui.row().classes('w-full justify-between items-center mb-1'):
        with ui.column().classes('gap-0'):
            ui.label('Project Workspace Controls').classes('text-base font-bold text-slate-800')
            ui.label('Configure orchestration guidelines and render dynamic style models.').classes('text-xs text-slate-500')
        
        def open_project_folder():
            import platform
            import subprocess
            base_dir = Path(get_setting("output_dir", "./output")).resolve()
            proj_dir = base_dir / project.name
            proj_dir.mkdir(parents=True, exist_ok=True)
            try:
                if platform.system() == "Windows":
                    os.startfile(proj_dir)
                elif platform.system() == "Darwin":
                    subprocess.Popen(["open", str(proj_dir)])
                else:
                    subprocess.Popen(["xdg-open", str(proj_dir)])
            except Exception as ex:
                ui.notify(f"Failed to open project folder: {str(ex)}", type="negative")

        async def force_sync_project():
            ui.notify("Scanning project files on disk...", type="info")
            await asyncio.to_thread(rescan_project_database_state, project.id, True)
            ui.notify("Sync complete!", type="positive")
            render_active_panel.refresh()
            if hasattr(state, 'active_header_refresh') and state.active_header_refresh:
                state.active_header_refresh()
            if hasattr(state, 'action_buttons_refresh') and state.action_buttons_refresh:
                state.action_buttons_refresh()

        with ui.row().classes('items-center gap-2'):
            ui.button(
                'Open Folder', 
                icon='folder_open', 
                on_click=open_project_folder
            ).props('flat dense').classes('text-xs text-slate-600')
            ui.button(
                'Sync with Disk',
                icon='sync',
                on_click=force_sync_project
            ).props('flat dense').classes('text-xs text-blue-600 hover:text-blue-800')
            ui.button(
                'Rollback Project',
                icon='history',
                on_click=rollback_dialog.open
            ).props('flat dense').classes('text-xs text-red-600 hover:text-red-800')
            ui.button(
                'Delete Project',
                icon='delete_forever',
                on_click=delete_dialog.open
            ).props('flat dense').classes('text-xs text-rose-600 hover:text-rose-800')
    
    # Refreshable Tab Router - Only renders the selected tab panel to achieve instant loading performance!
    @ui.refreshable
    def render_active_panel():
        active = state.active_project_tab
        if active == 'Dashboard':
            with ui.column().classes('w-full gap-4 min-w-0'):
                global render_dynamic_step_dashboard
                @ui.refreshable
                def render_dynamic_step_dashboard_local():
                    render_dashboard_view(
                        project, books,
                        start_transcribe_cb=start_transcribe_cb,
                        stop_cb=stop_transcribe_cb,
                        start_analysis_cb=start_analysis_cb,
                        start_pipeline_cb=start_pipeline_cb or (
                            lambda *args, **kwargs: None),
                        start_image_gen_cb=start_image_gen_cb,
                    )

                render_dynamic_step_dashboard = render_dynamic_step_dashboard_local
                render_dynamic_step_dashboard()

                @ui.refreshable
                def render_conditional_feeds():
                    status = state.project_status
                    if status not in ("Imported", "Transcribing", "Transcribed", "Generating Prompts"):
                        render_recent_images_feed()
                        
                render_conditional_feeds()
                
                with ui.card().classes('w-full border p-5 shadow-sm bg-white mt-4 gap-3'):
                    with ui.row().classes('w-full justify-between items-center'):
                        with ui.row().classes('items-center gap-2'):
                            ui.icon('terminal', size='sm', color='slate-700')
                            ui.label('Process Control Console').classes('text-sm font-bold text-slate-800')
                        ui.button('Clear Logs', on_click=lambda: (state.console_logs.clear(), log_widget.clear())).props('flat dense').classes('text-xs text-slate-500')
                    
                    log_widget = ui.log(max_lines=300).classes('w-full h-64 bg-slate-900 text-slate-100 font-mono text-xs p-3 rounded-lg leading-relaxed')
                    for line in state.console_logs:
                        log_widget.push(line)
                    
                    state.active_log_widget = log_widget
                    state.logs_pushed_index = len(state.console_logs)

                @ui.refreshable
                def render_conditional_prompt_feed():
                    status = state.project_status
                    if status not in ("Imported", "Transcribing"):
                        render_recent_prompts_feed()
                        
                render_conditional_prompt_feed()

                def safe_refresh():
                    try:
                        render_dynamic_step_dashboard.refresh()
                    except Exception:
                        pass
                    try:
                        render_conditional_feeds.refresh()
                    except Exception:
                        pass
                    try:
                        render_conditional_prompt_feed.refresh()
                    except Exception:
                        pass

                state.action_buttons_refresh = safe_refresh
                            
        elif active == 'Prompt-Gen Playground':
            from ui.pages.project.prompt_lab import render_prompt_lab
            render_prompt_lab(project, books)

        elif active == 'Characters':
            from ui.pages.project.characters_tab import render_characters_tab
            render_characters_tab(project, books)

        elif active == 'Source Text':
            render_source_text_tab(project, books)

        elif active == 'Style & Workflows':
            render_style_playground_tab(project, save_project_settings_cb)

        elif active == 'OIS Packager':
            from ui.pages.project.packager_playground import PackagerPlayground
            if not hasattr(state, 'packager_playground') or state.packager_playground.project_id != project.id:
                state.packager_playground = PackagerPlayground(project.id, project.name)
            state.packager_playground.render(project, books)

        # First time this tab is opened: show its short guide, unless the user
        # turned automatic guides off or has already seen this one.
        tab_guide.maybe_open(active)

    tab_switch_guard = {"programmatic": False}

    def handle_tab_change(e):
        state.active_project_tab = e.value
        if tab_switch_guard["programmatic"]:
            return
        if e.value == 'Style & Workflows':
            from ui.pages.project.style_playground import sync_style_playground_state
            sync_style_playground_state(project.name)
        render_active_panel.refresh()

    def open_project_tab(name: str) -> None:
        """Switch tabs from inside another panel (e.g. the dashboard's steps)."""
        tab_switch_guard["programmatic"] = True
        try:
            state.active_project_tab = name
            try:
                project_tabs.set_value(name)
            except Exception:
                pass
        finally:
            tab_switch_guard["programmatic"] = False
        if name == 'Style & Workflows':
            from ui.pages.project.style_playground import sync_style_playground_state
            sync_style_playground_state(project.name)

        # Deferred: the caller is a button inside the panel being replaced, and
        # rebuilding it synchronously deletes the handler's own slot.
        def refresh_later() -> None:
            try:
                render_active_panel.refresh()
            except Exception as ex:
                state.add_console_log(f"[Tabs] Could not switch to {name}: {ex}")

        try:
            asyncio.get_running_loop().call_soon(refresh_later)
        except RuntimeError:
            refresh_later()

    state.select_project_tab_cb = open_project_tab

    with ui.row().classes('w-full items-center justify-between gap-2 border-b flex-nowrap'):
        with ui.tabs(on_change=handle_tab_change).classes('flex-1 border-b-0 min-w-0') as project_tabs:
            tab_dash = ui.tab('Dashboard', icon='dashboard')
            tab_src = ui.tab('Source Text', icon='menu_book')
            tab_play = ui.tab('Prompt-Gen Playground', icon='science')
            tab_char = ui.tab('Characters', icon='face')
            tab_style = ui.tab('Style & Workflows', icon='brush')
            tab_pack = ui.tab('OIS Packager', icon='inventory_2')
        ui.button(
            'Guide',
            icon='help_outline',
            on_click=lambda: tab_guide.open(state.active_project_tab),
        ).props('flat dense no-caps').classes(
            'text-[11px] text-slate-500 hover:text-blue-600 shrink-0'
        ).tooltip('How this tab works — reopen its guide').mark('project-tab-guide-button')
        
    project_tabs.bind_value(state, 'active_project_tab')
        
    # Render active panel container
    with ui.column().classes('w-full mt-4'):
        render_active_panel()
