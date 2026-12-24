import json
import random
import io
import base64
import asyncio
import httpx
from pathlib import Path
from typing import Any, List, Dict, Optional, Callable
from PIL import Image, ImageDraw, ImageFont
from nicegui import ui
from sqlmodel import Session, select
from database.connection import engine, get_setting
from database.models import Book, Project
from ui import state
from ui.components.style_chooser_modal import StyleChooserModal
from services.character_manager import replace_character_tags_in_prompt
from services import style_library
from services import compat

def _spawn_ui_task(coro_fn: Callable, *args, **kwargs):
    """Start a background coroutine with the caller's UI client context.

    ``asyncio.create_task`` alone gives the new task an empty NiceGUI slot
    stack, so any ``ui.notify`` / UI update after the first ``await`` raises
    "The current slot cannot be determined". Capturing the client in the
    calling handler (or page render) and entering it for the task's lifetime
    keeps those updates valid without blocking the event handler.
    """
    try:
        client = ui.context.client
    except Exception:
        client = None

    async def runner():
        if client is not None:
            with client:
                return await coro_fn(*args, **kwargs)
        return await coro_fn(*args, **kwargs)

    return asyncio.create_task(runner())


# Module-level dialog and state holders
contact_sheet_dialog_ref = None
contact_sheet_base64 = ""
lora_chooser_dialog_ref = None
playground_image_dialog_ref = None
freeform_prompt_dialog_ref = None

# Static element references for the detail preview modal (prevents refresh bugs)
modal_title_label = None
modal_image_el = None
modal_no_image_placeholder = None
modal_prompt_label = None
modal_rendered_prompt_label = None
modal_quote_container = None
modal_quote_label = None
modal_download_btn = None

# Cache holders for ComfyUI API selections and local Benchmarked LoRAs
comfy_options_cache: Dict[str, List[str]] = {}
associated_loras_list: List[Dict[str, Any]] = []

lora_chooser_dialog_ref = None
chooser_active_node_id = None
chooser_selected_lora_id = None

# Track expansion state of auto-discovered parameter workflow nodes
expansion_states: Dict[str, bool] = {}

# Keep track of the active workflow that was last successfully analyzed
_last_analyzed_workflow: Optional[str] = None

# The project whose Style tab is currently rendered (needed by callbacks that
# only receive a role, not the project).
_active_project_name: Optional[str] = None

# Live element references for the shot-type style editor. The override markers
# are toggled in place rather than by rebuilding the editor, so typing in a
# textarea never loses focus.
_editor_wraps: Dict[str, Any] = {}
_editor_chips: Dict[str, Any] = {}
_editor_role_revert_btn = None
_editor_override_count_label = None
_style_dirty_label = None


def get_node_class_type(node_id: str) -> Optional[str]:
    """Resolves the raw class_type of a node inside the active ComfyUI workflow JSON."""
    val = state.style_selected_workflow
    if not val:
        return None
    wf_path = Path("./workflows") / val
    if not wf_path.exists():
        wf_path = Path("./Comfy_Workflows") / val
    if wf_path.exists():
        try:
            with open(wf_path, "r") as f:
                wf_json = json.load(f)
            node_data = wf_json.get(node_id, {})
            return node_data.get("class_type")
        except Exception:
            pass
    return None


def load_associated_loras():
    """Filters, sorts, and loads LoRAs associated with the current workflow from output/_lora_library/loras.csv."""
    global associated_loras_list
    associated_loras_list.clear()
    
    lora_csv = Path("./output/_lora_library/loras.csv")
    if not lora_csv.exists():
        return
        
    try:
        import csv
        with open(lora_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="|")
            rows = list(reader)
            
            # Filter for current selected workflow
            filtered = [
                row for row in rows 
                if row.get("workflow") == state.style_selected_workflow
            ]
            
            # Sort: favorites at the top (favorite == "True"), then alphabetically by filename
            def sort_key(item):
                is_fav = item.get("favorite") == "True"
                filename = Path(item.get("lora_path", "")).name.lower()
                return (not is_fav, filename)
                
            associated_loras_list = sorted(filtered, key=sort_key)
    except Exception as e:
        print(f"[Style-Playground] Error reading loras.csv: {str(e)}")


def resolve_best_model_match(available_checkpoints: List[str], workflow_name: str) -> Optional[str]:
    """Resolves the most appropriate available model filename based on the workflow context."""
    if not available_checkpoints or not workflow_name:
        return None
        
    workflow_lower = workflow_name.lower()
    
    # 1. Establish priority keywords based on target workflow
    if "sdxl" in workflow_lower:
        keywords = ["sdxl", "juggernaut", "lightning", "xl", "pony"]
    elif "z_image" in workflow_lower or "zit" in workflow_lower:
        keywords = ["z-image", "zit", "auraflow", "flux"]
    elif "anima" in workflow_lower:
        keywords = ["anima", "turbo"]
    else:
        keywords = []

    # 2. Search for the first checkpoint containing these priority identifiers
    for kw in keywords:
        for ckpt in available_checkpoints:
            if kw in ckpt.lower():
                return ckpt
                
    # 3. Fallback: return first alphabetically sorted choice if no match is found
    return available_checkpoints[0]


def save_default_to_workflow(workflow_name: str, node_id: str, param_key: str, value: Any) -> bool:
    """Writes an updated input value directly back to the active ComfyUI workflow JSON file."""
    # Save buttons are built when the panel renders, so their captured fallback
    # value can be stale after a control changes. The live override is the
    # user's current value and must win.
    live_overrides = state.style_workflow_overrides.get(node_id, {}) or {}
    if param_key in live_overrides:
        value = live_overrides[param_key]
    # False and 0 are legitimate defaults (a switch that ships off); only blanks
    # and a missing workflow are refused.
    if not workflow_name or value is None or (isinstance(value, str) and not value.strip()):
        return False
        
    wf_path = Path("./workflows") / workflow_name
    if not wf_path.exists():
        wf_path = Path("./Comfy_Workflows") / workflow_name
        
    if wf_path.exists():
        try:
            with open(wf_path, "r", encoding="utf-8") as f:
                wf_json = json.load(f)
            
            if node_id in wf_json:
                if "inputs" not in wf_json[node_id]:
                    wf_json[node_id]["inputs"] = {}
                wf_json[node_id]["inputs"][param_key] = value
                
                with open(wf_path, "w", encoding="utf-8") as f:
                    json.dump(wf_json, f, indent=2)
                
                # This value is now the workflow baseline, so drop the override
                # from the view, the Character base and every role delta.
                _drop_override_everywhere(node_id, param_key)
                        
                ui.notify(f"Saved default '{value}' into '{workflow_name}'!", type="positive")
                
                # Force reset active analyzed workflow cache to bypass matching guards
                global _last_analyzed_workflow
                _last_analyzed_workflow = None
                
                # Re-analyze fresh workflow defaults and hydrate parameters
                handle_style_workflow_change(workflow_name, clear_overrides=False)
                
                render_workflow_overrides_ui.refresh()
                return True
        except Exception as e:
            ui.notify(f"Failed to update workflow file: {str(e)}", type="negative")
    return False


async def async_load_comfy_and_lora_choices():
    """Fetches model and sampler selection options from ComfyUI API object_info in a background task."""
    global comfy_options_cache
    comfy_options_cache.clear()
    
    # Refresh LoRA options from local loras.csv
    load_associated_loras()
    
    comfy_url = get_setting("comfy_url", "127.0.0.1:8188")
    if "http" in comfy_url:
        comfy_url = comfy_url.replace("http://", "").replace("https://", "").strip("/")
        
    from services.comfy_client import ComfyClient
    client = ComfyClient(comfy_url)
    
    # Quick connection heartbeat test
    is_online = await asyncio.to_thread(client.check_connection)
    state.comfy_online = is_online
    
    if not is_online:
        render_workflow_overrides_ui.refresh()
        return

    for node_id, data in list(state.style_discovered_params.items()):
        node_type = data["type"]
        params = data["params"]
        
        class_type = get_node_class_type(node_id)
        if not class_type:
            continue
            
        param_keys = []
        if node_type == "model_loader":
            param_keys = [params.get("model_param_key", "ckpt_name")]
        elif node_type == "lora_loader":
            param_keys = ["lora_name"]
        elif node_type == "clip_loader":
            param_keys = [params.get("clip_param_key", "clip_name")]
            if "clip_param_key2" in params:
                param_keys.append(params["clip_param_key2"])
        elif node_type == "vae_loader":
            param_keys = ["vae_name"]
        elif node_type == "sampler":
            param_keys = ["sampler_name", "scheduler"]
        elif node_type == "basic_scheduler":
            param_keys = ["scheduler"]
        elif node_type == "sampler_select":
            param_keys = ["sampler_name"]
        elif node_type == "resolution_selector":
            param_keys = ["aspect_ratio"]
            
        for param_key in param_keys:
            try:
                async with httpx.AsyncClient() as client_http:
                    resp = await client_http.get(f"http://{comfy_url}/object_info/{class_type}", timeout=2.0)
                    if resp.status_code == 200:
                        res_json = resp.json()
                        choices = res_json.get(class_type, {}).get("input", {}).get("required", {}).get(param_key, [[]])[0]
                        if isinstance(choices, list) and choices:
                            cache_key = f"{node_id}:{param_key}"
                            comfy_options_cache[cache_key] = sorted(choices)
                            
                            # --- SMART MODEL AUTO-POPULATION ---
                            if node_type == "model_loader" and param_key not in state.style_workflow_overrides.get(node_id, {}):
                                current_val = params.get(param_key, "")
                                if not current_val or current_val not in choices:
                                    best_match = resolve_best_model_match(choices, state.style_selected_workflow)
                                    if best_match:
                                        update_override_state(node_id, param_key, best_match)
                                        
            except Exception:
                pass
                
    render_workflow_overrides_ui.refresh()


# --- LoRA trigger words ---
# A LoRA's trigger words are carried inside the active role's Style Prompt
# Suffix. The last fragment injected per LoRA node is remembered so switching
# LoRAs can strip the previous one; the LoRA library is the fallback, which
# keeps removal working after a restart when this in-memory map is gone.
_lora_trigger_injections: Dict[str, str] = {}


def _lora_triggers_for(lora_path: Optional[str]) -> str:
    """The trigger string the library records for a LoRA path ('' when none)."""
    if not lora_path:
        return ""
    for item in associated_loras_list:
        if item.get("lora_path") == lora_path:
            raw = (item.get("triggers") or "").strip()
            return "" if raw == "." else raw
    return ""


def _tidy_suffix_commas(text: str) -> str:
    """Collapse the comma seams left behind when a trigger fragment is removed."""
    cleaned = text
    while ", ," in cleaned:
        cleaned = cleaned.replace(", ,", ",")
    while ",," in cleaned:
        cleaned = cleaned.replace(",,", ",")
    cleaned = cleaned.replace("  ", " ").strip()
    if cleaned.endswith(","):
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def _write_style_suffix(value: str) -> None:
    _commit_text_field("prompt_suffix", value)
    try:
        render_style_text_editor.refresh()
    except Exception:
        pass


def _insert_lora_triggers(fragment: str) -> None:
    """Place trigger words at the head of the active role's suffix."""
    if not fragment:
        return
    current = getattr(state, _VIEW_ATTRS["prompt_suffix"])
    if fragment in current:
        return
    stripped = current.strip()
    body = stripped[1:].lstrip() if stripped.startswith(",") else stripped
    _write_style_suffix(f", {fragment}, {body}" if body else f", {fragment}")


def swap_lora_triggers(node_id: str, previous_lora_path: Optional[str], new_triggers: str) -> str:
    """Swap one LoRA's trigger words for another inside the active role's suffix.

    The outgoing fragment is found from what we last injected for this node, then
    from the previously selected LoRA's library entry - the fallback is what lets
    removal work across a restart. A new trigger of ``.`` (or blank) inserts
    nothing, so the suffix is simply left clean. Returns the fragment now present
    in the suffix, or ``''`` when the new LoRA has none.
    """
    previous = _lora_trigger_injections.get(node_id) or _lora_triggers_for(previous_lora_path)
    if previous:
        current = getattr(state, _VIEW_ATTRS["prompt_suffix"])
        if previous in current:
            _write_style_suffix(_tidy_suffix_commas(current.replace(previous, "")))

    raw = (new_triggers or "").strip()
    fragment = "" if raw == "." else raw
    if fragment:
        _insert_lora_triggers(fragment)
        _lora_trigger_injections[node_id] = fragment
    else:
        _lora_trigger_injections.pop(node_id, None)
    return fragment


def open_lora_chooser_modal(node_id: str):
    """Pre-selects the active LoRA and opens the Visual LoRA Chooser overlay."""
    global chooser_active_node_id, chooser_selected_lora_id
    chooser_active_node_id = node_id
    
    current_override_lora = state.style_workflow_overrides.get(node_id, {}).get("lora_name")
    chooser_selected_lora_id = None
    if current_override_lora:
        for item in associated_loras_list:
            if item["lora_path"] == current_override_lora:
                chooser_selected_lora_id = item["id"]
                break
                
    if lora_chooser_dialog_ref:
        lora_chooser_dialog_ref.open()
        render_lora_chooser_content.refresh()


# Tracker dict for LoRA sidebar rows to preserve scroll positioning
lora_row_elements: Dict[str, ui.row] = {}

@ui.refreshable
def render_lora_preview_panel():
    """Visual selection preview showcasing trigger words and 2x2 grids of completed sample images."""
    global chooser_selected_lora_id, chooser_active_node_id
    
    selected_lora = next((l for l in associated_loras_list if l["id"] == chooser_selected_lora_id), None)
    
    with ui.column().classes('h-full flex flex-col gap-3 justify-between'):
        if selected_lora:
            with ui.column().classes('w-full gap-2 flex-1 min-h-0'):
                ui.label(Path(selected_lora["lora_path"]).name).classes('text-base font-bold text-slate-800')
                
                triggers = selected_lora.get("triggers", "").strip()
                if triggers and triggers != ".":
                    with ui.row().classes('w-full p-2 bg-blue-50 rounded border border-blue-100 text-xs items-center gap-1'):
                        ui.icon('bolt', color='blue', size='xs')
                        ui.label("Triggers:").classes('font-bold text-blue-800')
                        ui.label(triggers).classes('font-mono font-semibold text-blue-700')
                else:
                    ui.label("(No trigger words configured for this LoRA)").classes('text-xs text-slate-400 italic')
                    
                # Retrieve first 4 samples for styling demonstration
                lora_dir = Path("./output/_lora_library") / selected_lora["id"]
                sample_images = []
                if lora_dir.exists():
                    sample_images = sorted(list(lora_dir.glob("*.png")))[:4]
                    
                if sample_images:
                    with ui.grid(columns=2).classes('w-full gap-3 mt-1 overflow-y-auto flex-1 p-1'):
                        for img_path in sample_images:
                            ui.image(str(img_path)).props('fit=contain').classes('w-full rounded border shadow-sm')
                else:
                    with ui.column().classes('w-full flex-1 items-center justify-center border border-dashed rounded bg-slate-50 text-slate-400'):
                        ui.icon('photo_library', size='lg')
                        ui.label("No benchmark images rendered yet for this LoRA.").classes('text-xs text-center')

            # Dialog action panel
            with ui.row().classes('w-full justify-end gap-3 border-t pt-2 flex-shrink-0'):
                ui.button('Cancel', on_click=lambda: lora_chooser_dialog_ref.close() if lora_chooser_dialog_ref else None).props('flat color=slate')
                
                def apply_selection():
                    if selected_lora and chooser_active_node_id:
                        node_id = chooser_active_node_id
                        # Capture the outgoing LoRA before the override is rewritten,
                        # so its trigger words can be swapped out of the suffix.
                        previous_lora_path = state.style_workflow_overrides.get(node_id, {}).get("lora_name")
                        update_override_state(node_id, "lora_name", selected_lora["lora_path"])
                        update_override_state(node_id, "strength_model", float(selected_lora["strength"]))

                        fragment = swap_lora_triggers(
                            node_id, previous_lora_path, selected_lora.get("triggers", "")
                        )
                        if fragment:
                            ui.notify(
                                f"Selected LoRA and set trigger words in the suffix: '{fragment}'",
                                type="positive"
                            )
                        else:
                            ui.notify("Selected LoRA successfully!", type="positive")

                        lora_chooser_dialog_ref.close()
                        render_workflow_overrides_ui.refresh()
                        
                ui.button('Accept & Apply', on_click=apply_selection).classes('bg-blue-600 hover:bg-blue-700 text-white font-bold text-xs h-9')


@ui.refreshable
def render_lora_chooser_content():
    """Visual selection matrix showcasing trigger words and 2x2 grids of completed sample images."""
    global chooser_selected_lora_id, chooser_active_node_id
    lora_row_elements.clear()  # Clear row reference cache on rebuild
    
    if not associated_loras_list:
        with ui.column().classes('w-full items-center justify-center p-12 text-slate-400'):
            ui.icon('grid_off', size='lg')
            ui.label("No benchmarked LoRAs found for this workflow.").classes('text-xs text-center mt-2')
            ui.label("Run benchmarks in the LoRA Contact Sheets tool to see them here.").classes('text-[10px] text-slate-400 text-center')
        return

    if not chooser_selected_lora_id and associated_loras_list:
        chooser_selected_lora_id = associated_loras_list[0]["id"]

    with ui.grid(columns='240px 1fr').classes('w-full h-[500px] gap-4'):
        # LEFT SIDEBAR: Benchmarked LoRA list
        with ui.column().classes('border-r pr-2 gap-1 overflow-y-auto h-full'):
            for lora in associated_loras_list:
                is_selected = lora["id"] == chooser_selected_lora_id
                bg_color = "bg-blue-50 border-blue-200 text-blue-700 font-bold" if is_selected else "hover:bg-slate-50 border-transparent text-slate-700"
                
                row_el = ui.row().classes(f'w-full p-2 rounded-lg border cursor-pointer transition-colors items-center justify-between {bg_color}')
                lora_row_elements[lora["id"]] = row_el
                
                def select_lora_item(lid=lora["id"]):
                    global chooser_selected_lora_id
                    old_id = chooser_selected_lora_id
                    chooser_selected_lora_id = lid
                    
                    # Transition class styles in-place to avoid rebuilding elements and losing scroll state
                    if old_id in lora_row_elements and lora_row_elements[old_id]:
                        try:
                            lora_row_elements[old_id].classes(
                                add='hover:bg-slate-50 border-transparent text-slate-700',
                                remove='bg-blue-50 border-blue-200 text-blue-700 font-bold'
                            )
                        except Exception:
                            pass
                            
                    if lid in lora_row_elements and lora_row_elements[lid]:
                        try:
                            lora_row_elements[lid].classes(
                                add='bg-blue-50 border-blue-200 text-blue-700 font-bold',
                                remove='hover:bg-slate-50 border-transparent text-slate-700'
                            )
                        except Exception:
                            pass
                    
                    # Refresh only the right-hand preview column
                    render_lora_preview_panel.refresh()
                    
                with row_el.on('click', select_lora_item):
                    with ui.row().classes('items-center gap-1 truncate flex-1'):
                        if lora.get("favorite") == "True":
                            ui.icon('star', color='amber-500', size='14px').classes('flex-shrink-0')
                        ui.label(Path(lora["lora_path"]).name).classes('text-xs truncate')
                    ui.label(f"str: {float(lora['strength']):.1f}").classes('text-[9px] text-slate-400 flex-shrink-0')

        # RIGHT PREVIEW PANEL: Sample Grid & Selection Metadata
        render_lora_preview_panel()
                    

def create_contact_sheet(base64_list: list, overlay_text: str = "") -> Optional[bytes]:
    """Stitches completed base64 image strings into a single PNG grid stamped with sequential digits (1, 2, 3...)
    and an optional custom bottom-center evaluation text banner."""
    images = []
    for img_str in base64_list:
        if not img_str:
            continue
        try:
            if "," in img_str:
                img_str = img_str.split(",", 1)[1]
            img_data = base64.b64decode(img_str)
            img = Image.open(io.BytesIO(img_data))
            images.append(img)
        except Exception:
            pass

    if not images:
        return None

    num_imgs = len(images)
    cols = min(4, num_imgs)
    rows = (num_imgs + cols - 1) // cols

    tile_w, tile_h = images[0].size
    grid_img = Image.new("RGB", (cols * tile_w, rows * tile_h), (255, 255, 255))

    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols

        if img.size != (tile_w, tile_h):
            img = img.resize((tile_w, tile_h), Image.Resampling.LANCZOS)

        grid_img.paste(img, (c * tile_w, r * tile_h))

        # Render simple sequential numbers (1, 2, 3...) instead of row/col coordinates
        label_text = str(idx + 1)

        draw = ImageDraw.Draw(grid_img)
        box_w = int(tile_w * 0.08) if tile_w > 400 else 40
        box_h = int(tile_h * 0.08) if tile_h > 400 else 40
        bx0 = c * tile_w
        by0 = r * tile_h
        bx1 = bx0 + box_w
        by1 = by0 + box_h
        
        draw.rectangle([bx0, by0, bx1, by1], fill=(15, 15, 15))

        font = None
        try:
            font = ImageFont.truetype("arial.ttf", size=int(box_h * 0.55))
        except Exception:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", size=int(box_h * 0.55))
            except Exception:
                font = ImageFont.load_default()

        # Adjust text layout horizontally for sequential digits
        draw.text((bx0 + int(box_w * 0.35), by0 + int(box_h * 0.18)), label_text, fill=(255, 255, 255), font=font)

    # Apply global custom evaluation text overlay bottom-center
    clean_overlay = overlay_text.strip()
    if clean_overlay:
        draw = ImageDraw.Draw(grid_img)
        overlay_font_size = max(16, int(grid_img.height * 0.035))
        
        overlay_font = None
        try:
            overlay_font = ImageFont.truetype("arial.ttf", size=overlay_font_size)
        except Exception:
            try:
                overlay_font = ImageFont.truetype("DejaVuSans.ttf", size=overlay_font_size)
            except Exception:
                overlay_font = ImageFont.load_default()

        # Measure text boundaries safely
        try:
            left, top, right, bottom = draw.textbbox((0, 0), clean_overlay, font=overlay_font)
            text_w = right - left
            text_h = bottom - top
        except AttributeError:
            # Fallback for older PIL installations
            text_w = len(clean_overlay) * (overlay_font_size * 0.6)
            text_h = overlay_font_size

        padding_x = 24
        padding_y = 12
        rect_w = text_w + padding_x * 2
        rect_h = text_h + padding_y * 2

        # Center horizontally, stick to the lower edge
        rx0 = (grid_img.width - rect_w) // 2
        ry0 = grid_img.height - rect_h - 24
        rx1 = rx0 + rect_w
        ry1 = ry0 + rect_h

        # Dark background banner and white text overlay
        draw.rectangle([rx0, ry0, rx1, ry1], fill=(15, 15, 15))
        draw.text((rx0 + padding_x, ry0 + padding_y), clean_overlay, fill=(255, 255, 255), font=overlay_font)

    out_buf = io.BytesIO()
    grid_img.save(out_buf, format="PNG")
    return out_buf.getvalue()

def open_playground_image_modal(img_src: str, title: str, prompt: str, quote: str = "",
                                item: Any = None):
    """Safely mutates the persistent dialog elements in-place and triggers the overlay.

    ``item`` is the card this prompt came from; it carries the story position, so
    the "rendered" preview shows the description that shot would actually use.
    """
    global playground_image_dialog_ref, modal_title_label, modal_image_el, modal_no_image_placeholder
    global modal_prompt_label, modal_rendered_prompt_label, modal_quote_container, modal_quote_label, modal_download_btn
    
    if not playground_image_dialog_ref:
        return
    
    # 1. Update text metadata
    if modal_title_label:
        modal_title_label.set_text(title)
    if modal_prompt_label:
        modal_prompt_label.set_text(prompt)
        
    # Resolve rendered prompt at the card's position (Base when it has none).
    rendered_prompt = render_prompt_at_position(item, prompt=prompt)

    if modal_rendered_prompt_label:
        modal_rendered_prompt_label.set_text(rendered_prompt)
    
    # 2. Toggle and update the image container vs. placeholder
    if modal_image_el and modal_no_image_placeholder:
        if img_src:
            modal_image_el.set_source(img_src)
            modal_image_el.visible = True
            modal_no_image_placeholder.visible = False
            if modal_download_btn:
                modal_download_btn.visible = True
                modal_download_btn.on('click', lambda: ui.download(img_src, filename="rendered_playground_image.png"))
        else:
            modal_image_el.set_source("")
            modal_image_el.visible = False
            modal_no_image_placeholder.visible = True
            if modal_download_btn:
                modal_download_btn.visible = False
            
    # 3. Handle quote display context
    if modal_quote_container and modal_quote_label:
        if quote:
            modal_quote_label.set_text(f'"{quote}"')
            modal_quote_container.visible = True
        else:
            modal_quote_label.set_text("")
            modal_quote_container.visible = False
            
    playground_image_dialog_ref.open()


def open_freeform_prompt_modal(project_name: str):
    """Opens the freeform 'Custom Prompt' dialog for hand-written prompt rendering."""
    if not freeform_prompt_dialog_ref:
        return
    freeform_prompt_dialog_ref.open()


def _get_resolved_workflow_settings() -> List[str]:
    """Helper to compile currently adjustable settings, merging workflow defaults and overrides."""
    lines = []
    if not state.style_discovered_params:
        return ["*No adjustable parameters detected or loaded for this workflow.*"]
    
    for node_id, data in state.style_discovered_params.items():
        node_title = data["title"]
        node_type = data["type"]
        params = data["params"]
        overrides = state.style_workflow_overrides.get(node_id, {})
        
        lines.append(f"- **{node_title} (ID: {node_id})**:")
        if node_type == "sampler":
            steps = overrides.get("steps", params.get("steps"))
            cfg = overrides.get("cfg", params.get("cfg"))
            sampler = overrides.get("sampler_name", params.get("sampler_name", "euler"))
            scheduler = overrides.get("scheduler", params.get("scheduler", "normal"))
            lines.append(f"  - `steps`: {steps}")
            lines.append(f"  - `cfg`: {cfg}")
            lines.append(f"  - `sampler_name`: {sampler}")
            lines.append(f"  - `scheduler`: {scheduler}")
        elif node_type == "resolution":
            w = overrides.get("width", params.get("width"))
            h = overrides.get("height", params.get("height"))
            lines.append(f"  - `width`: {w}")
            lines.append(f"  - `height`: {h}")
        elif node_type == "resolution_selector":
            ratio = overrides.get("aspect_ratio", params.get("aspect_ratio"))
            mp = overrides.get("megapixels", params.get("megapixels"))
            mult = overrides.get("multiple", params.get("multiple"))
            lines.append(f"  - `aspect_ratio`: {ratio}")
            lines.append(f"  - `megapixels`: {mp}")
            lines.append(f"  - `multiple`: {mult}")
        elif node_type == "lora_loader":
            lora_name = overrides.get("lora_name", params.get("lora_name"))
            strength = overrides.get("strength_model", params.get("strength_model"))
            lines.append(f"  - `lora_name`: {lora_name}")
            lines.append(f"  - `strength_model`: {strength}")
        elif node_type == "model_loader":
            pk = params.get("model_param_key", "ckpt_name")
            model = overrides.get(pk, params.get(pk, ""))
            lines.append(f"  - `{pk}`: {model}")
        elif node_type == "clip_loader":
            pk = params.get("clip_param_key", "clip_name")
            clip = overrides.get(pk, params.get(pk, ""))
            lines.append(f"  - `{pk}`: {clip}")
        elif node_type == "vae_loader":
            vae = overrides.get("vae_name", params.get("vae_name", ""))
            lines.append(f"  - `vae_name`: {vae}")
        elif node_type == "primitive_boolean":
            val = overrides.get("value", params.get("value"))
            lines.append(f"  - `value`: {val}")
        elif node_type == "switch":
            val = overrides.get("switch", params.get("switch"))
            enables = params.get("enables", "")
            lines.append(f"  - `switch`: {val}" + (f"  (enables {enables})" if enables else ""))
        elif node_type == "skip_layer_guidance":
            single = overrides.get("single_layers", params.get("single_layers", ""))
            double = overrides.get("double_layers", params.get("double_layers", ""))
            start = overrides.get("start_percent", params.get("start_percent"))
            end = overrides.get("end_percent", params.get("end_percent"))
            gate = params.get("gate_node", "")
            lines.append(f"  - `single_layers`: {single}")
            lines.append(f"  - `double_layers`: {double}")
            lines.append(f"  - `start_percent`: {start}")
            lines.append(f"  - `end_percent`: {end}")
            if gate:
                gate_params = state.style_discovered_params.get(gate, {}).get("params", {})
                gate_on = state.style_workflow_overrides.get(gate, {}).get(
                    "switch", gate_params.get("switch", False))
                lines.append(f"  - gated by switch `{gate}`: {'on' if gate_on else 'off'}")
            
    return lines


def copy_style_settings_to_clipboard(project_name: str = "Active Project"):
    """Formats active style selections, ComfyUI parameters, and test prompts into structured Markdown."""
    resolved_settings = "\n".join(_get_resolved_workflow_settings())
    
    lines = [
        "### ABI-Pipeline Style Playground Report",
        f"**Project**: {project_name}",
        f"**Active Preset**: {state.style_selected_preset}",
        f"**Base Workflow**: {state.style_selected_workflow}",
        "",
        "#### Style Templates",
        f"**Style Prompt Prefix**:\n```\n{state.style_prompt_prefix}\n```",
        f"**Style Prompt Suffix**:\n```\n{state.style_prompt_suffix}\n```",
        f"**Style Negative Prompt**:\n```\n{state.style_negative_prompt}\n```",
        "",
        "#### Adjustable Workflow Settings:",
        resolved_settings,
        "",
        "#### Generated Scenes Context Map:",
    ]

    # Resolve project ID
    with Session(engine) as session:
        project_obj = session.exec(select(Project).where(Project.name == project_name)).first()
        project_id = project_obj.id if project_obj else None

    for idx, item in enumerate(state.style_test_prompts):
        is_dict = isinstance(item, dict)
        chap = item.get("chapter", 1) if is_dict else 1
        sec = item.get("shot", idx + 1) if is_dict else idx + 1
        p_text = item.get("prompt", "") if is_dict else item
        quote = item.get("quote", "") if is_dict else ""
        seed = state.style_test_seeds[idx] if idx < len(state.style_test_seeds) else state.style_image_seed

        label = str(idx + 1)

        lines.append(f"- **[{label}] Ch {chap}, Scene {sec}** (Seed: {seed})")
        if quote:
            lines.append(f"  - *Source Quote*: \"{quote}\"")
        lines.append(f"  - *Extracted Prompt*: {p_text}")
        
        # Append expanded Rendered Prompt
        rendered_p = render_prompt_at_position(item, project_id, p_text)
        lines.append(f"  - *Rendered Prompt*: {rendered_p}")

    full_text = "\n".join(lines)
    ui.clipboard.write(full_text)
    ui.notify("Style configuration & prompt context copied to clipboard!", type="positive")


def copy_style_primer_to_clipboard(project_name: str):
    """Formats a diagnostic visual style framework primer and copies it to clipboard."""
    resolved_settings = "\n".join(_get_resolved_workflow_settings())
    
    # Resolve project ID
    with Session(engine) as session:
        project_obj = session.exec(select(Project).where(Project.name == project_name)).first()
        project_id = project_obj.id if project_obj else None

    scenes_lines = []
    for idx, item in enumerate(state.style_test_prompts):
        is_dict = isinstance(item, dict)
        chap = item.get("chapter", 1) if is_dict else 1
        sec = item.get("shot", idx + 1) if is_dict else idx + 1
        p_text = item.get("prompt", "") if is_dict else item
        quote = item.get("quote", "") if is_dict else ""
        seed = state.style_test_seeds[idx] if idx < len(state.style_test_seeds) else state.style_image_seed

        label = str(idx + 1)

        scenes_lines.append(f"- **[{label}] Ch {chap}, Scene {sec}** (Seed: {seed})")
        if quote:
            scenes_lines.append(f"  - *Source Quote*: \"{quote}\"")
        scenes_lines.append(f"  - *Visual Prompt (Extracted)*: {p_text}")
        
        # Append expanded Rendered Prompt
        rendered_p = render_prompt_at_position(item, project_id, p_text)
        scenes_lines.append(f"  - *Visual Prompt (Rendered)*: {rendered_p}")
    
    scenes_str = "\n".join(scenes_lines) if scenes_lines else "*No test scenes generated yet.*"

    primer_text = (
        f"I am using a local AI book illustration pipeline called ABI-Pipeline for my project: '{project_name}'. "
        "I need your expert help tuning and debugging my active visual style preset, ComfyUI settings, and descriptive prompts.\n\n"
        "Below is the current visual orchestration configuration and the resulting visual prompts extracted from our transcript:\n\n"
        "### ARTISTIC STYLE TEMPLATES:\n"
        f"- **Style Prompt Prefix (Appended at front)**:\n  ```text\n  {state.style_prompt_prefix}\n  ```\n"
        f"- **Style Prompt Suffix (Appended at end)**:\n  ```text\n  {state.style_prompt_suffix}\n  ```\n"
        f"- **Style Negative Prompt (Avoid list)**:\n  ```text\n  {state.style_negative_prompt}\n  ```\n\n"
        "--------------------------------------------------------------------------------\n\n"
        "### ADJUSTABLE WORKFLOW SETTINGS:\n"
        f"**Base Workflow**: {state.style_selected_workflow}\n"
        f"{resolved_settings}\n\n"
        "--------------------------------------------------------------------------------\n\n"
        "### CURRENT RUN DATA (PROMPTS & METADATA):\n"
        f"**Volume Selected**: {state.playground_book_selection}\n"
        f"{scenes_str}\n\n"
        "--------------------------------------------------------------------------------\n\n"
        "### MY SPECIFIC ADJUSTMENT REQUEST:\n"
        "[Insert your request here, e.g. 'My rendered images look way too realistic, and the lighting is harsh. "
        "Looking at my Style Prefix/Suffix and active adjustable parameters (like CFG and sampler choice above), what changes "
        "do you recommend to achieve a softer, hand-drawn look? Please suggest updated style templates or parameter values!']"
    )
    
    ui.clipboard.write(primer_text)
    ui.notify("Style AI Primer copied! Paste this first, then upload or paste your results.", type="positive", icon="psychology")


def download_contact_sheet():
    """Generates and triggers download of the stitched contact sheet PNG file."""
    completed_images = [img for img in state.style_test_images if img is not None]
    if not completed_images:
        ui.notify("Generate test images first.", type="warning")
        return
    sheet_bytes = create_contact_sheet(completed_images, state.style_contact_sheet_overlay)
    if sheet_bytes:
        ui.download(sheet_bytes, filename=f"style_grid_{state.style_selected_preset}.png")
    else:
        ui.notify("Failed to assemble download file.", type="negative")


def open_contact_sheet_modal():
    """Compiles completed renderings and opens the contact sheet modal overlay."""
    global contact_sheet_base64, contact_sheet_dialog_ref
    
    completed_images = [img for img in state.style_test_images if img is not None]
    if not completed_images:
        ui.notify("No completed images in current visual feed. Run style test first!", type="warning")
        return

    sheet_bytes = create_contact_sheet(completed_images, state.style_contact_sheet_overlay)
    if not sheet_bytes:
        ui.notify("Failed to stitch contact sheet images.", type="negative")
        return

    encoded = base64.b64encode(sheet_bytes).decode("utf-8")
    contact_sheet_base64 = f"data:image/png;base64,{encoded}"

    if contact_sheet_dialog_ref:
        contact_sheet_dialog_ref.open()
        render_contact_sheet_preview.refresh(contact_sheet_base64)


@ui.refreshable
def render_contact_sheet_preview(base64_data: str):
    """Renders the compiled, high-resolution contact sheet preview inside the modal."""
    if not base64_data:
        ui.label("Stitching preview, please wait...").classes('text-xs text-slate-400')
        return
    ui.image(base64_data).props('fit=contain').classes('w-full max-h-[70vh] rounded-lg border shadow-sm bg-slate-50/20')


def reroll_test_scenes(project_name: str, book_name: str):
    """Pulls a completely new set of random test scenes from the active book volume."""
    setattr(state, 'style_prompt_seed', random.randint(100000, 999999))
    draw_style_test_sample(project_name, book_name)
    ui.notify("Pulled new random test scenes!", type="info")


async def regenerate_single_card(project_name: str, idx: int):
    """Randomizes the seed for a single scene card and immediately triggers independent rendering."""
    if idx >= len(state.style_test_prompts):
        return

    # Randomize only this scene's seed
    state.style_test_seeds[idx] = random.randint(100000, 999999)
    state.style_test_images[idx] = "LOADING"
    render_style_playground_cards.refresh()

    comfy_url = get_setting("comfy_url", "127.0.0.1:8188")
    if "http" in comfy_url:
        comfy_url = comfy_url.replace("http://", "").replace("https://", "").strip("/")

    wf_path = Path("./workflows") / state.style_selected_workflow
    if not wf_path.exists():
        wf_path = Path("./Comfy_Workflows") / state.style_selected_workflow

    if not wf_path.exists():
        state.style_test_images[idx] = None
        render_style_playground_cards.refresh()
        ui.notify(f"Workflow '{state.style_selected_workflow}' not found.", type="negative")
        return

    try:
        with open(wf_path, "r") as f:
            workflow_json = json.load(f)
    except Exception as e:
        state.style_test_images[idx] = None
        render_style_playground_cards.refresh()
        ui.notify(f"Failed to load workflow: {str(e)}", type="negative")
        return

    from services.comfy_client import ComfyClient
    client = ComfyClient(comfy_url)

    item = state.style_test_prompts[idx]
    raw_prompt = item["prompt"] if isinstance(item, dict) else item
    seed = state.style_test_seeds[idx]

    # Resolve project ID
    with Session(engine) as session:
        project_obj = session.exec(select(Project).where(Project.name == project_name)).first()
        project_id = project_obj.id if project_obj else None

    # Replace bracketed character tags at this card's own position, so the
    # sample matches what the renderer would draw for that shot.
    prompt_text = render_prompt_at_position(item, project_id, raw_prompt)

    # Render with the style of the shot role this card was sampled for.
    role = item.get("shot_role") if isinstance(item, dict) else None
    eff = style_library.effective(current_style_set(), role)

    def run_single():
        return client.generate_image_sync(
            workflow_json=workflow_json,
            prompt_text=prompt_text,
            neg_prompt_text=eff["negative_prompt"],
            seed=seed,
            overrides=eff["overrides"],
            prefix=eff["prompt_prefix"],
            suffix=eff["prompt_suffix"]
        )

    try:
        img_bytes, logs = await asyncio.to_thread(run_single)
        if img_bytes:
            encoded = base64.b64encode(img_bytes).decode("utf-8")
            state.style_test_images[idx] = f"data:image/png;base64,{encoded}"
        else:
            state.style_test_images[idx] = None
            ui.notify("Single render produced no output.", type="warning")

        for line in logs.split("\n"):
            if line.strip():
                state.add_console_log(line)
    except Exception as e:
        state.style_test_images[idx] = None
        state.add_console_log(f"[Style-Playground] Single card render failed: {str(e)}")
        ui.notify(f"Render failed: {str(e)}", type="negative")
    finally:
        render_style_playground_cards.refresh()


def list_available_workflows() -> list:
    """Discovers .json workflows inside local './workflows' directory."""
    workflows_dir = Path("./workflows")
    workflows_dir.mkdir(parents=True, exist_ok=True)
    legacy_dir = Path("./Comfy_Workflows")
    
    found = [f.name for f in workflows_dir.glob("*.json")]
    if legacy_dir.exists():
        found.extend([f.name for f in legacy_dir.glob("*.json")])
    return sorted(list(set(found)))


ROLE_LABELS = {
    "character": "Character (base)",
    "wide": "Wide",
    "insert": "Insert",
    "single": "Single",
}

_ROLE_BADGE_COLORS = {
    "character": "blue",
    "wide": "teal",
    "insert": "deep-orange",
    "single": "grey",
}

# Text field -> the view global that mirrors it for the active role.
_VIEW_ATTRS = {
    "prompt_prefix": "style_prompt_prefix",
    "prompt_suffix": "style_prompt_suffix",
    "negative_prompt": "style_negative_prompt",
}


def current_style_set() -> Dict[str, Any]:
    """The in-memory style set: Character base plus per-role deltas."""
    return {
        "workflow": state.style_selected_workflow,
        "prompt_prefix": state.style_base_style.get("prompt_prefix", ""),
        "prompt_suffix": state.style_base_style.get("prompt_suffix", ""),
        "negative_prompt": state.style_base_style.get("negative_prompt", ""),
        "overrides": state.style_base_style.get("overrides", {}),
        "roles": state.style_role_overrides,
    }


def apply_style_role_view() -> None:
    """Rewrite the view globals to the effective style of the active role."""
    eff = style_library.effective(current_style_set(), state.style_active_role)
    state.style_prompt_prefix = eff["prompt_prefix"]
    state.style_prompt_suffix = eff["prompt_suffix"]
    state.style_negative_prompt = eff["negative_prompt"]
    state.style_workflow_overrides = eff["overrides"]


def _persist_project_settings(project_id: Optional[int] = None) -> None:
    """Write the project's settings file so the chosen style survives a reopen.

    The Style tab is the only place the user picks a style, so it has to be the
    place that records it - previously nothing wrote it until image generation
    started, which is why the choice appeared to be forgotten.
    """
    pid = project_id or getattr(state, "active_project_id", None)
    if not pid:
        return
    try:
        from services.project_settings import save_project_settings_to_disk
        save_project_settings_to_disk(pid)
    except Exception as e:
        state.add_console_log(f"[Style] Could not save project settings: {e}")


def _style_set_payload() -> Dict[str, Any]:
    """The on-disk representation of the in-memory style set."""
    data = {
        "name": state.style_preset_save_name or state.style_selected_preset,
        "workflow": state.style_selected_workflow,
        "prompt_prefix": state.style_base_style.get("prompt_prefix", ""),
        "prompt_suffix": state.style_base_style.get("prompt_suffix", ""),
        "negative_prompt": state.style_base_style.get("negative_prompt", ""),
        "overrides": state.style_base_style.get("overrides", {}),
    }
    if state.style_role_overrides:
        data["roles"] = {r: dict(d) for r, d in state.style_role_overrides.items()}
    return data


def commit_active_style_set() -> None:
    """Flush the in-memory style set to ``styles/<name>.json``.

    Called before a render pass so the batch uses exactly what the Style tab
    shows, matching the playground's long-standing behaviour of testing unsaved
    drafts. Silent by design - the Save button is still what names a new set.
    """
    name = (state.style_selected_preset or "").strip()
    if not name or name == "default":
        return
    try:
        style_library.save_style_set(name, _style_set_payload())
    except Exception as e:
        state.add_console_log(f"[Style] Could not persist style set '{name}': {e}")


def _style_signature(data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    data = data or {}
    return {
        "workflow": data.get("workflow", "") or "",
        "prompt_prefix": data.get("prompt_prefix", "") or "",
        "prompt_suffix": data.get("prompt_suffix", "") or "",
        "negative_prompt": data.get("negative_prompt", "") or "",
        "overrides": data.get("overrides") or {},
        "roles": style_library.role_deltas(data),
    }


def style_is_dirty() -> bool:
    """True when the edited style differs from what is on disk."""
    name = (state.style_selected_preset or "").strip()
    if not name:
        return False
    return _style_signature(style_library.load_style_set(name)) != _style_signature(current_style_set())


def _sync_style_dirty() -> None:
    if _style_dirty_label is None:
        return
    try:
        _style_dirty_label.set_text("Unsaved changes" if style_is_dirty() else "Saved")
    except Exception:
        pass


def _role_has_overrides(role: Optional[str] = None) -> bool:
    role = role or state.style_active_role
    return role != style_library.BASE_ROLE and bool(state.style_role_overrides.get(role))


def _sync_editor_highlight() -> None:
    """Reflect override state on the editor in place (no rebuild, so no focus loss)."""
    role = state.style_active_role
    is_base = role == style_library.BASE_ROLE
    delta = state.style_role_overrides.get(role, {})

    for field, wrap in _editor_wraps.items():
        overridden = (not is_base) and (field in delta)
        try:
            if overridden:
                wrap.classes(add='border-amber-400 bg-amber-50/40 rounded-r')
                wrap.classes(remove='border-transparent')
            else:
                wrap.classes(add='border-transparent')
                wrap.classes(remove='border-amber-400 bg-amber-50/40 rounded-r')
        except Exception:
            pass
        chip = _editor_chips.get(field)
        if chip is not None:
            try:
                chip.visible = overridden
            except Exception:
                pass

    if _editor_role_revert_btn is not None:
        try:
            _editor_role_revert_btn.visible = _role_has_overrides(role)
        except Exception:
            pass
    if _editor_override_count_label is not None:
        try:
            _editor_override_count_label.set_text(
                f"{len(state.style_role_overrides)} shot type(s) overridden"
            )
        except Exception:
            pass


def _sampled_roles() -> set:
    roles = set()
    for item in state.style_test_prompts:
        if isinstance(item, dict) and item.get("shot_role"):
            roles.add(style_library.normalize_role(item["shot_role"]))
    return roles


def scenes_match_shot_types() -> bool:
    """True when the loaded tester scenes already match the active shot-type mode.

    The tester pre-samples scenes, so changing the Definition's shot type (or the
    volume's plan on disk) leaves that sample stale - and the Test button would
    render the wrong shot type's style. This is the check the button runs first.
    """
    if state.style_freeform_active:
        return True
    if not state.style_test_prompts:
        return False
    if state.style_test_role_mode == "variety":
        return True
    target = (state.style_active_role if state.style_test_role_mode == "current"
              else style_library.normalize_role(state.style_test_role_mode))
    return _sampled_roles() == {target}


def test_style_preset(project_name: str) -> None:
    """Re-sample if the loaded scenes no longer match the shot type, then render."""
    if not state.style_freeform_active and not scenes_match_shot_types():
        if state.playground_book_selection:
            draw_style_test_sample(project_name, state.playground_book_selection)
            state.add_console_log(
                "[Style-Playground] Scene sample did not match the active shot type - re-sampled."
            )
    _spawn_ui_task(execute_style_playground_batch, project_name)


def _commit_text_field(field: str, value: str, role: Optional[str] = None) -> None:
    """Record a text edit against the Character base or the active role."""
    role = role or state.style_active_role
    setattr(state, _VIEW_ATTRS[field], value)

    if role == style_library.BASE_ROLE:
        state.style_base_style[field] = value
    else:
        delta = state.style_role_overrides.setdefault(role, {})
        if value == state.style_base_style.get(field, ""):
            # Landed back on the inherited value: no override needed.
            delta.pop(field, None)
            if not delta:
                state.style_role_overrides.pop(role, None)
        else:
            delta[field] = value

    # Mark the change immediately rather than waiting for a role switch.
    _sync_editor_highlight()
    _sync_style_dirty()


def revert_style_field(field: str, role: Optional[str] = None) -> None:
    """Drop one field's override so the role inherits Character again."""
    role = role or state.style_active_role
    if role == style_library.BASE_ROLE:
        return
    delta = state.style_role_overrides.get(role)
    if delta:
        delta.pop(field, None)
        if not delta:
            state.style_role_overrides.pop(role, None)
    apply_style_role_view()


def revert_style_role(role: Optional[str] = None) -> None:
    """Drop every override for one role."""
    role = role or state.style_active_role
    state.style_role_overrides.pop(role, None)
    apply_style_role_view()


def select_style_role(role: str) -> None:
    """Switch which shot type's style the Definition panel edits."""
    state.style_active_role = style_library.normalize_role(role)
    apply_style_role_view()

    # In "Current" mode the tester mirrors the Definition's shot type, so bring
    # the loaded scenes along instead of leaving the previous role's sample up.
    if (state.style_test_role_mode == "current" and not state.style_freeform_active
            and _active_project_name and state.playground_book_selection):
        draw_style_test_sample(_active_project_name, state.playground_book_selection)

    try:
        render_style_text_editor.refresh()
        render_workflow_overrides_ui.refresh()
        render_style_playground_cards.refresh()
    except Exception:
        pass


@ui.refreshable
def render_style_text_editor():
    """Prefix / Suffix / Negative editors for the active role."""
    global _editor_role_revert_btn
    role = state.style_active_role
    is_base = role == style_library.BASE_ROLE
    delta = state.style_role_overrides.get(role, {})

    _editor_wraps.clear()
    _editor_chips.clear()

    with ui.column().classes('w-full gap-2'):
        if is_base:
            with ui.row().classes('w-full items-center gap-1.5 p-2 bg-blue-50 border border-blue-100 rounded'):
                ui.icon('info', size='16px', color='blue')
                ui.label(
                    'This is the base style. Every other shot type inherits it unless overridden.'
                ).classes('text-[10px] text-blue-800 leading-normal')

        for field, label in (
            ("prompt_prefix", "Style Prompt Prefix"),
            ("prompt_suffix", "Style Prompt Suffix"),
            ("negative_prompt", "Style Negative Prompt"),
        ):
            overridden = field in delta
            with ui.column().classes(
                'w-full gap-0 pl-2 border-l-4 ' +
                ('border-amber-400 bg-amber-50/40 rounded-r' if overridden else 'border-transparent')
            ) as wrap:
                with ui.row().classes('w-full items-center justify-end gap-1') as chip:
                    ui.icon('layers', size='12px', color='amber')
                    ui.label(f'Overridden for {ROLE_LABELS.get(role, role)}').classes('text-[9px] font-bold text-amber-700')
                    ui.button(
                        icon='undo',
                        on_click=lambda f=field: (
                            revert_style_field(f),
                            render_style_text_editor.refresh(),
                            render_workflow_overrides_ui.refresh(),
                        )
                    ).props('flat round dense size=xs').classes('text-amber-700').tooltip('Revert to Character')
                chip.visible = overridden

                ui.textarea(
                    label=label,
                    value=getattr(state, _VIEW_ATTRS[field]),
                    on_change=lambda e, f=field: _commit_text_field(f, e.value)
                ).classes('w-full text-xs').props('outlined autogrow')

            _editor_wraps[field] = wrap
            _editor_chips[field] = chip

        _editor_role_revert_btn = ui.button(
            f'Revert all {ROLE_LABELS.get(role, role)} overrides',
            icon='restart_alt',
            on_click=lambda: (
                revert_style_role(),
                render_style_text_editor.refresh(),
                render_workflow_overrides_ui.refresh(),
            )
        ).props('flat dense no-caps').classes('text-[10px] text-amber-700 self-start')
        _editor_role_revert_btn.visible = _role_has_overrides(role)



def load_style_presets() -> list:
    """Style-set names on disk (plus the implicit 'default')."""
    return style_library.list_style_sets()


def load_style_preset_by_name(name: str):
    """Load a style set: Character base, per-role deltas, workflow, node overrides."""
    from ui.components.style_chooser_modal import ensure_default_style_exists
    ensure_default_style_exists()

    # Pre-populate the save preset input box with the active style's name
    state.style_preset_save_name = name

    data = style_library.load_style_set(name)
    if not data:
        # Missing/empty file: keep whatever style is currently loaded rather than
        # blanking it, so a stale preset name cannot wipe the panel.
        state.add_console_log(f"[Style] Style set '{name}' not found on disk; keeping the current style.")
        return

    workflow = data.get("workflow")
    if workflow:
        handle_style_workflow_change(workflow, clear_overrides=False)

    state.style_base_style = style_library.base_style(data)
    state.style_role_overrides = style_library.role_deltas(data)
    if state.style_active_role not in style_library.ROLES:
        state.style_active_role = style_library.BASE_ROLE
    apply_style_role_view()

    try:
        render_style_text_editor.refresh()
        render_workflow_overrides_ui.refresh()
    except Exception:
        pass
    _sync_editor_highlight()
    _sync_style_dirty()


def save_style_preset_by_name(name: str):
    """Write the Character base and every role delta to styles/<name>.json."""
    name_clean = name.strip().replace(" ", "_")
    if not name_clean:
        ui.notify("Please enter a valid Style name.", type="negative")
        return

    data = _style_set_payload()
    data["name"] = name

    try:
        style_library.save_style_set(name_clean, data)
        state.style_selected_preset = name_clean
        state.style_preset_save_name = name_clean
        # Remember the choice for this project, not just the process.
        _persist_project_settings()
        _sync_style_dirty()
        count = len(state.style_role_overrides)
        ui.notify(
            f"Style set '{name_clean}' saved"
            + (f" with {count} role override(s)." if count else "."),
            type="positive"
        )
    except Exception as e:
        ui.notify(f"Failed to save preset: {str(e)}", type="negative")


def _drop_override_everywhere(node_id: str, param_key: str) -> None:
    """Remove one node parameter from the base, every role and the view.

    Used when a value is promoted to the workflow's baseline default: the
    override is meaningless afterwards, and leaving it behind in a role delta
    would resurrect it the next time that role's view is rebuilt.
    """
    base_overrides = state.style_base_style.setdefault("overrides", {})
    base_node = base_overrides.get(node_id)
    if base_node:
        base_node.pop(param_key, None)
        if not base_node:
            base_overrides.pop(node_id, None)

    for role in list(state.style_role_overrides.keys()):
        delta = state.style_role_overrides[role]
        role_overrides = delta.get("overrides", {})
        role_node = role_overrides.get(node_id)
        if role_node:
            role_node.pop(param_key, None)
            if not role_node:
                role_overrides.pop(node_id, None)
            if not role_overrides:
                delta.pop("overrides", None)
            if not delta:
                state.style_role_overrides.pop(role, None)

    view_node = state.style_workflow_overrides.get(node_id)
    if view_node:
        view_node.pop(param_key, None)
        if not view_node:
            state.style_workflow_overrides.pop(node_id, None)

    _sync_style_dirty()


def update_override_state(node_id: str, key: str, value: Any):
    """Record a node-parameter edit against the base or the active role.

    The view is updated first so the overrides UI keeps rendering what the user
    just set. The change is then persisted to the Character base or the active
    role's delta, pruning the delta when it lands back on the base value.
    """
    state.style_workflow_overrides.setdefault(node_id, {})[key] = value
    role = state.style_active_role

    if role == style_library.BASE_ROLE:
        state.style_base_style.setdefault("overrides", {}).setdefault(node_id, {})[key] = value
        _sync_style_dirty()
        return

    delta = state.style_role_overrides.setdefault(role, {})
    role_overrides = delta.setdefault("overrides", {})
    base_node = state.style_base_style.get("overrides", {}).get(node_id, {})

    if key in base_node and base_node[key] == value:
        role_overrides.get(node_id, {}).pop(key, None)
        if not role_overrides.get(node_id):
            role_overrides.pop(node_id, None)
        if not role_overrides:
            delta.pop("overrides", None)
        if not delta:
            state.style_role_overrides.pop(role, None)
    else:
        role_overrides.setdefault(node_id, {})[key] = value

    _sync_editor_highlight()
    _sync_style_dirty()


def analyze_node_for_warnings(node_id: str, data: dict) -> List[str]:
    """Analyzes a discovered node and returns a list of warnings if configurations are blank."""
    warnings = []
    node_type = data["type"]
    params = data.get("params", {})
    overrides = state.style_workflow_overrides.get(node_id, {})
    
    if node_type == "lora_loader":
        lora_name = overrides.get("lora_name", params.get("lora_name", ""))
        if not lora_name or lora_name == "":
            warnings.append("No LoRA specified. This node will be bypassed or may cause an error.")
    elif node_type == "model_loader":
        pk = params.get("model_param_key", "ckpt_name")
        model_name = overrides.get(pk, params.get(pk, ""))
        if not model_name or model_name == "":
            warnings.append("No checkpoint selected. A checkpoint model is required to load.")
    elif node_type == "vae_loader":
        vae_name = overrides.get("vae_name", params.get("vae_name", ""))
        if not vae_name or vae_name == "":
            warnings.append("No VAE selected. Verify if your workflow relies on a loaded VAE or baked checkpoint VAE.")
    return warnings


def handle_style_workflow_change(val: str, clear_overrides: bool = True):
    """Reads a ComfyUI JSON, introspects active sampler/latents, and rebuilds dynamic UI sliders."""
    global _last_analyzed_workflow
    if not val:
        return
        
    # Guard: If this workflow is already analyzed and matches the requested workflow,
    # skip to avoid clearing overrides or performing redundant file reads/analysis.
    if _last_analyzed_workflow == val and state.style_discovered_params:
        return

    state.style_selected_workflow = val
    
    wf_path = Path("./workflows") / val
    if not wf_path.exists():
        wf_path = Path("./Comfy_Workflows") / val
        
    if wf_path.exists():
        try:
            with open(wf_path, "r") as f:
                wf_json = json.load(f)
            from services.comfy_client import ComfyClient
            
            comfy_url = get_setting("comfy_url", "127.0.0.1:8188")
            if "http" in comfy_url:
                comfy_url = comfy_url.replace("http://", "").replace("https://", "").strip("/")
            client = ComfyClient(comfy_url)
            
            state.style_discovered_params = client.analyze_workflow(wf_json)
            if clear_overrides:
                # Node ids are specific to the previous graph, so every override
                # (base and per-role) is dropped when the workflow changes.
                state.style_base_style["overrides"] = {}
                state.style_role_overrides = {}
                state.style_workflow_overrides = {}
            
            # Commit the successfully analyzed workflow name
            _last_analyzed_workflow = val
            ui.notify(f"Analyzed workflow '{val}'. Discovered {len(state.style_discovered_params)} overrides.", type="info")
            
            # Auto-expand nodes with active configuration warnings
            for node_id, data in state.style_discovered_params.items():
                warnings = analyze_node_for_warnings(node_id, data)
                if warnings:
                    expansion_states[node_id] = True
                else:
                    expansion_states[node_id] = expansion_states.get(node_id, False)

            # Fire-and-forget back-end loading of drop-down options from ComfyUI API and CSV
            _spawn_ui_task(async_load_comfy_and_lora_choices)
            
        except Exception as e:
            ui.notify(f"Failed to analyze workflow: {str(e)}", type="warning")
            state.style_discovered_params.clear()
            _last_analyzed_workflow = None
            
    render_workflow_overrides_ui.refresh()


def _sampled_indices(df, count: int, prompt_seed: int, mode: str) -> List[int]:
    """Row indices to sample for a resolved role mode.

    ``"variety"`` takes one row per available shot role and fills the rest from
    the remaining pool. Any other mode filters to that role, falling back to the
    whole frame when the volume has no scene of it - so a card can always be
    rendered with the role style it was picked for.
    """
    roles = df["shot_role"].tolist()
    if mode == "variety":
        chosen: List[int] = []
        for role in style_library.ROLES:
            pool = [i for i, r in zip(df.index, roles) if r == role]
            if pool:
                chosen.append(random.Random(f"{prompt_seed}:{role}").choice(pool))
        remaining = [i for i in df.index if i not in set(chosen)]
        random.Random(prompt_seed).shuffle(remaining)
        chosen += remaining[:max(0, count - len(chosen))]
        return chosen[:count]

    target = style_library.normalize_role(mode)
    pool = [i for i, r in zip(df.index, roles) if r == target]
    if not pool:
        pool = list(df.index)
    if not pool:
        return []
    return sorted(random.Random(prompt_seed).sample(pool, min(count, len(pool))))


def fetch_real_prompts(project_name: str, book_name: str, count: int = 4,
                       prompt_seed: int = 42, role_mode: str = "current") -> List[Dict[str, Any]]:
    """Samples scenes from the volume's prompts.csv for the style tester.

    Each item carries the ``shot_role`` it should be rendered with, so the tester
    previews the same per-role style the batch renderer will apply, and the
    ``book_id`` / ``chapter`` / ``shot`` position, so character descriptions
    resolve at the point in the story the shot came from rather than at the
    character's Base event.
    """
    import pandas as pd

    # Resolve the position keys once; the items carry them so no card render has
    # to look them up again.
    project_id = book_id = None
    with Session(engine) as session:
        project = session.exec(
            select(Project).where(Project.name == project_name)).first()
        if project:
            project_id = project.id
            book = session.exec(
                select(Book)
                .where(Book.project_id == project.id)
                .where(Book.name == book_name)).first()
            book_id = book.id if book else None
    
    csv_paths = [
        Path(f"./output/{project_name}/{book_name}/prompts.csv"),
        Path(f"./output/{project_name}/{book_name}_prompts.csv"),
        Path(f"./output/{project_name}/{book_name}/{book_name}_prompts.csv"),
        Path(f"./output/{project_name}/{project_name}_prompts.csv"),
        Path(f"./output/{project_name}_prompts.csv")
    ]

    mode = "variety" if role_mode == "variety" else (
        state.style_active_role if role_mode == "current" else style_library.normalize_role(role_mode)
    )
    
    items: List[Dict[str, Any]] = []
    for path in csv_paths:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path, sep='|')
            df.columns = compat.normalize_fieldnames(list(df.columns))
            if 'shot_role' not in df.columns:
                # Legacy volume generated before shot roles were recorded.
                df['shot_role'] = ''

            valid_df = df.dropna(subset=['prompt'])
            valid_df = valid_df[valid_df['prompt'].str.strip().str.lower() != 'none']
            valid_df = valid_df[valid_df['prompt'].str.strip() != '']
            if valid_df.empty:
                break

            valid_df = valid_df.reset_index(drop=True).copy()
            valid_df['shot_role'] = valid_df['shot_role'].fillna('').astype(str).str.strip().str.lower()
            valid_df.loc[~valid_df['shot_role'].isin(style_library.ROLES), 'shot_role'] = style_library.BASE_ROLE

            for i in _sampled_indices(valid_df, count, prompt_seed, mode):
                row = valid_df.loc[i]
                role = style_library.normalize_role(row.get('shot_role')) if mode == "variety" else mode
                items.append({
                    "book": book_name,
                    "book_id": book_id,
                    "project_id": project_id,
                    "chapter": int(row.get('chapter', 1)),
                    "shot": int(row.get('shot', 1)),
                    "prompt": str(row['prompt']).strip(),
                    "quote": str(row.get('quote', '')).strip(),
                    "shot_role": role,
                })
            break
        except Exception:
            pass

    if not items:
        from services.prompt_engine import fetch_test_chunks
        fallback_role = style_library.BASE_ROLE if mode == "variety" else mode
        chunks = fetch_test_chunks(project_name, book_name, count=count, mode="Seeded Random")
        if chunks:
            for idx, chunk in enumerate(chunks):
                items.append({
                    "book": book_name,
                    "book_id": book_id,
                    "project_id": project_id,
                    "chapter": 1,
                    "shot": idx + 1,
                    "prompt": f"Generating from raw passage fallback: {chunk[:80]}...",
                    "quote": chunk,
                    "shot_role": fallback_role,
                })
                
    return items


def _character_state_args(item: Any) -> Dict[str, Any]:
    """``book_id`` / ``chapter`` / ``shot`` for resolving a character's state.

    Empty for an item with no real story position (a hand-written freeform
    prompt), which leaves the compiler on the Base event - the only position such
    a prompt has.
    """
    if not isinstance(item, dict):
        return {}
    book_id = item.get("book_id")
    chapter = item.get("chapter")
    shot = item.get("shot")
    if not book_id or not chapter:
        return {}
    args = {"book_id": int(book_id), "chapter_num": int(chapter)}
    if shot:
        args["shot_num"] = int(shot)
    return args


def render_prompt_at_position(item: Any, project_id: Optional[int] = None,
                              prompt: Optional[str] = None) -> str:
    """Compile ``[Name]`` tags for one card, at that card's own story position.

    The renderer resolves a description positionally: the latest event at or
    before ``(book, chapter, shot)``. The playground called the same compiler
    without a position, so every sample resolved to the character's Base event -
    the first description in the first volume - which is why a character kept
    being drawn with whatever they carried at the start of the series no matter
    which scene was sampled.
    """
    if prompt is None:
        prompt = item.get("prompt", "") if isinstance(item, dict) else str(item)
    if not project_id and isinstance(item, dict):
        project_id = item.get("project_id")
    if not project_id:
        project_id = state.active_project_id
    if not project_id:
        return prompt
    return replace_character_tags_in_prompt(
        prompt, project_id,
        getattr(state, "style_enabled_character_traits", {}),
        getattr(state, "style_use_sentence_structure", True),
        **_character_state_args(item),
    )


def draw_style_test_sample(project_name: str, book_name: str):
    """Pulls randomized visual prompt scenes using the active state.style_prompt_seed for consistency."""
    # Loading book scenes explicitly hands the card list back to book mode.
    state.style_freeform_active = False
    state.style_test_prompts = fetch_real_prompts(
        project_name=project_name,
        book_name=book_name,
        count=state.style_chunk_count,
        prompt_seed=state.style_prompt_seed,
        role_mode=state.style_test_role_mode,
    )
    
    if state.style_use_random_image_seed:
        state.style_test_seeds = [random.randint(100000, 999999) for _ in range(len(state.style_test_prompts))]
    else:
        state.style_test_seeds = [state.style_image_seed] * len(state.style_test_prompts)
        
    state.style_test_images = [None] * len(state.style_test_prompts)
    try:
        render_style_playground_cards.refresh()
    except Exception:
        pass

def sync_style_playground_state(project_name: str):
    """Re-evaluates available transcripts/prompts and refreshes the style playground cards and overrides."""
    # Freeform prompts are user-authored, not book-derived. Never resample or
    # clear them here, otherwise re-entering the tab would discard the prompt.
    if state.style_freeform_active:
        return

    if not state.playground_book_selection:
        state.style_has_source_material = False
        state.style_test_prompts = []
        state.style_test_images = []
        try:
            render_style_playground_cards.refresh()
        except Exception:
            pass
        return
        
    output_base = Path(get_setting("output_dir", "./output")).resolve()
    book_dir = output_base / project_name / state.playground_book_selection
    
    transcript_exists = (book_dir / "transcript.txt").exists()
    prompts_exists = (book_dir / "prompts.csv").exists()
    state.style_has_source_material = transcript_exists or prompts_exists
    
    # Check for transition states
    has_fallbacks = False
    if state.style_test_prompts:
        has_fallbacks = any(
            (item.get("prompt", "") if isinstance(item, dict) else item).startswith("Generating from raw passage fallback:")
            for item in state.style_test_prompts
        )
        
    should_initialize = not state.style_test_prompts and state.style_has_source_material
    should_upgrade = has_fallbacks and prompts_exists
    
    if should_initialize or should_upgrade:
        draw_style_test_sample(project_name, state.playground_book_selection)
        
    if not state.style_has_source_material:
        state.style_test_prompts = []
        state.style_test_images = []
        
    try:
        render_style_playground_cards.refresh()
        render_workflow_overrides_ui.refresh()
    except Exception:
        pass


async def execute_style_playground_batch(project_name: str):
    """Executes the test batch against ComfyUI, passing the correct dynamic prompt key."""
    if not state.style_selected_workflow:
        ui.notify("Please select a workflow first.", type="warning")
        return
        
    if not state.comfy_online:
        ui.notify("Cannot run test: ComfyUI is offline. Please launch ComfyUI and retry connection.", type="negative", icon="cloud_off")
        return
        
    comfy_url = get_setting("comfy_url", "127.0.0.1:8188")
    if "http" in comfy_url:
        comfy_url = comfy_url.replace("http://", "").replace("https://", "").strip("/")
        
    wf_path = Path("./workflows") / state.style_selected_workflow
    if not wf_path.exists():
        wf_path = Path("./Comfy_Workflows") / state.style_selected_workflow
        
    if not wf_path.exists():
        ui.notify(f"Workflow file '{state.style_selected_workflow}' not found.", type="negative")
        return
        
    try:
        with open(wf_path, "r") as f:
            workflow_json = json.load(f)
    except Exception as e:
        ui.notify(f"Failed to load workflow JSON: {str(e)}", type="negative")
        return

    state.style_playground_loading = True
    state.style_test_images = [None] * len(state.style_test_prompts)
    render_style_playground_cards.refresh()

    from services.comfy_client import ComfyClient
    client = ComfyClient(comfy_url)

    # Resolve project ID
    with Session(engine) as session:
        project_obj = session.exec(select(Project).where(Project.name == project_name)).first()
        project_id = project_obj.id if project_obj else None

    for idx, item in enumerate(state.style_test_prompts):
        if state.style_use_random_image_seed:
            seed = state.style_test_seeds[idx]
        else:
            seed = state.style_image_seed
            state.style_test_seeds[idx] = seed
            
        raw_prompt = item["prompt"] if isinstance(item, dict) else item

        # Replace bracketed character tags at this card's own position.
        prompt_text = render_prompt_at_position(item, project_id, raw_prompt)

        # Each card renders with the style of the shot role it was sampled for.
        role = item.get("shot_role") if isinstance(item, dict) else None
        eff = style_library.effective(current_style_set(), role)

        def run_image():
            return client.generate_image_sync(
                workflow_json=workflow_json,
                prompt_text=prompt_text,
                neg_prompt_text=eff["negative_prompt"],
                seed=seed,
                overrides=eff["overrides"],
                prefix=eff["prompt_prefix"],
                suffix=eff["prompt_suffix"]
            )
            
        try:
            img_bytes, logs = await asyncio.to_thread(run_image)
            if img_bytes:
                encoded = base64.b64encode(img_bytes).decode("utf-8")
                state.style_test_images[idx] = f"data:image/png;base64,{encoded}"
            
            for line in logs.split("\n"):
                state.add_console_log(line)
        except Exception as e:
            state.add_console_log(f"[Style-Playground] Exception generating sample card {idx+1}: {str(e)}")
            
        render_style_playground_cards.refresh()

    state.style_playground_loading = False
    render_style_playground_cards.refresh()
    ui.notify("Visual test batch processing complete!", type="positive")


def _resolve_active_workflow_json() -> Optional[Dict[str, Any]]:
    """Loads the currently selected ComfyUI API workflow JSON, or None if unavailable.

    Mirrors the resolution order used by execute_style_playground_batch
    ('./workflows', then the legacy './Comfy_Workflows'), kept separate so the
    existing book-driven batch path is left untouched.
    """
    wf_path = Path("./workflows") / state.style_selected_workflow
    if not wf_path.exists():
        wf_path = Path("./Comfy_Workflows") / state.style_selected_workflow

    if not wf_path.exists():
        ui.notify(f"Workflow file '{state.style_selected_workflow}' not found.", type="negative")
        return None

    try:
        with open(wf_path, "r") as f:
            return json.load(f)
    except Exception as e:
        ui.notify(f"Failed to load workflow JSON: {str(e)}", type="negative")
        return None


async def execute_style_freeform_batch(project_name: str):
    """Renders user-authored prompts through the active workflow/overrides/LoRAs.

    Mirrors execute_style_playground_batch but sources prompt text from the
    freeform modal instead of prompts.csv. Character-tag replacement is skipped
    because freeform text carries no #tags# markup, and the Style Prefix/Suffix
    are applied only when the user opts in.
    """
    prompt_text = (state.style_freeform_prompt or "").strip()
    if not prompt_text:
        ui.notify("Enter a prompt to render.", type="warning")
        return

    if not state.style_selected_workflow:
        ui.notify("Please select a workflow first.", type="warning")
        return

    if not state.comfy_online:
        ui.notify("Cannot run: ComfyUI is offline. Please launch ComfyUI and retry connection.", type="negative", icon="cloud_off")
        return

    workflow_json = _resolve_active_workflow_json()
    if not workflow_json:
        return

    # Clamp the requested batch size to the supported 1-4 range.
    try:
        count = int(state.style_freeform_batch_size)
    except (TypeError, ValueError):
        count = 1
    count = max(1, min(4, count))

    comfy_url = get_setting("comfy_url", "127.0.0.1:8188")
    if "http" in comfy_url:
        comfy_url = comfy_url.replace("http://", "").replace("https://", "").strip("/")

    use_modifiers = bool(state.style_freeform_use_style_modifiers)
    eff = style_library.effective(current_style_set(), state.style_active_role)
    prefix = eff["prompt_prefix"] if use_modifiers else ""
    suffix = eff["prompt_suffix"] if use_modifiers else ""

    # Take over the shared card list so results land in the existing thumbnails.
    # Each entry gets a fresh random seed so batch runs explore variations.
    state.style_freeform_active = True
    state.style_test_prompts = [
        {"prompt": prompt_text, "quote": "", "chapter": 0, "shot": i + 1}
        for i in range(count)
    ]
    state.style_test_seeds = [random.randint(100000, 999999) for _ in range(count)]
    state.style_test_images = ["LOADING"] * count
    state.style_playground_loading = True
    render_style_playground_cards.refresh()

    from services.comfy_client import ComfyClient
    client = ComfyClient(comfy_url)

    for idx in range(count):
        seed = state.style_test_seeds[idx]

        def run_image(seed=seed):
            return client.generate_image_sync(
                workflow_json=workflow_json,
                prompt_text=prompt_text,
                neg_prompt_text=eff["negative_prompt"],
                seed=seed,
                overrides=eff["overrides"],
                prefix=prefix,
                suffix=suffix
            )

        logs = ""
        try:
            img_bytes, logs = await asyncio.to_thread(run_image)
            if img_bytes:
                encoded = base64.b64encode(img_bytes).decode("utf-8")
                state.style_test_images[idx] = f"data:image/png;base64,{encoded}"
            else:
                state.style_test_images[idx] = None
                ui.notify("Render produced no output.", type="warning")
        except Exception as e:
            state.style_test_images[idx] = None
            state.add_console_log(f"[Freeform] Exception rendering card {idx+1}: {str(e)}")
            ui.notify(f"Render failed: {str(e)}", type="negative")

        for line in logs.split("\n"):
            if line.strip():
                state.add_console_log(line)

        render_style_playground_cards.refresh()

    state.style_playground_loading = False
    render_style_playground_cards.refresh()
    ui.notify(f"Custom prompt rendered ({count} image{'s' if count > 1 else ''}).", type="positive")


style_chooser_instance = None

def help_icon(title: str, description: str, additional_details: Optional[List[str]] = None):
    """Renders a styled custom help icon with a clean, dark-themed structured tooltip."""
    icon_el = ui.icon('help_outline').classes('text-slate-400 hover:text-blue-500 cursor-help ml-1.5 text-sm transition-colors')
    with icon_el:
        with ui.tooltip().classes('bg-slate-950 text-slate-200 p-4 rounded-xl border border-slate-800 max-w-sm shadow-2xl flex flex-col gap-1.5'):
            ui.label(title).classes('text-blue-400 text-[11px] font-black uppercase tracking-wider')
            ui.separator().classes('bg-slate-800/80 my-0.5')
            ui.label(description).classes('text-[11px] leading-relaxed text-slate-300 font-medium')
            if additional_details:
                ui.separator().classes('bg-slate-800/80 my-0.5')
                with ui.column().classes('gap-1 w-full'):
                    for line in additional_details:
                        ui.label(line).classes('text-[10px] text-slate-400 font-medium leading-normal')


def open_style_chooser_modal_globally():
    """Triggers the StyleChooserModal instantly from any page view."""
    global style_chooser_instance
    
    def apply_style_preset_cb(selected_name: str):
        state.style_selected_preset = selected_name
        load_style_preset_by_name(selected_name)
        # Record the choice on the project so it is still selected after a reopen.
        _persist_project_settings()
        ui.notify(f"Applied visual style: {selected_name}", type="positive")
        if hasattr(state, 'action_buttons_refresh') and state.action_buttons_refresh:
            state.action_buttons_refresh()
            
    if style_chooser_instance is None:
        style_chooser_instance = StyleChooserModal(on_apply=apply_style_preset_cb)
    
    style_chooser_instance.open(current_selection=state.style_selected_preset)


@ui.refreshable
def render_workflow_overrides_ui():
    if not state.style_discovered_params:
        ui.label("No customizable nodes discovered in this workflow.").classes('text-xs text-slate-400 italic')
        return

    with ui.column().classes('w-full gap-3 bg-slate-50 p-3 rounded-lg border mt-2'):
        # Heartbeat connection state header
        with ui.row().classes('w-full items-center justify-between'):
            with ui.row().classes('items-center gap-1'):
                ui.label("Workflow overrides (Auto-Discovered)").classes('text-xs font-bold text-slate-700')
                help_icon(
                    title="Workflow Overrides",
                    description="Dynamically adjust ComfyUI node variables for this style set.",
                    additional_details=[
                        "• Edits apply to the shot type selected in the Style & Workflow Definition above.",
                        "• Character is the base; a change made on another shot type only affects that shot type.",
                        "• Save (Disk Icon): Writes settings back to the base workflow JSON file, setting new baseline defaults for all styles using it."
                    ]
                )
                ui.badge(f"Editing: {ROLE_LABELS.get(state.style_active_role, state.style_active_role)}", color="indigo") \
                    .classes('text-[10px] font-bold')
            
            if state.comfy_online:
                ui.badge("🟢 ComfyUI Online", color="emerald").classes('text-[10px] font-bold')
            else:
                ui.badge("🔴 ComfyUI Offline", color="rose").classes('text-[10px] font-bold').tooltip("Boot up ComfyUI on port 8188 to sync checkpoints and samplers")


        # Connection error details and fallback prompt
        if not state.comfy_online:
            with ui.column().classes('w-full p-3 bg-rose-50 border border-rose-200 text-rose-800 rounded-lg gap-1 text-xs'):
                with ui.row().classes('items-center gap-1.5'):
                    ui.icon('cloud_off', color='rose', size='xs')
                    ui.label("ComfyUI Connection Missing").classes('font-bold text-[12px]')
                ui.label("Your local ComfyUI application is offline or unreachable. Dropdowns will be empty or limited to cached fallbacks. Launch ComfyUI to reload models.").classes('text-[10px] leading-relaxed text-rose-700')
                ui.button("Retry Connection", icon="sync", on_click=lambda: _spawn_ui_task(async_load_comfy_and_lora_choices)) \
                    .classes('bg-rose-600 hover:bg-rose-700 text-white text-[10px] font-bold px-2 py-1 h-7 mt-1 rounded self-start')

        for node_id, data in state.style_discovered_params.items():
            node_title = data["title"]
            node_type = data["type"]
            params = data["params"]
            
            # Ensure we track the expanded state across UI refreshes
            if node_id not in expansion_states:
                expansion_states[node_id] = False
            
            # Evaluate warnings on the active node
            node_warnings = analyze_node_for_warnings(node_id, data)
            
            if node_type in ("primitive_boolean", "switch"):
                # A ComfySwitchNode carries its boolean on `switch`, a primitive
                # boolean on `value`. The override key has to match the workflow's
                # own input name or comfy_client drops it silently on submit.
                toggle_key = "switch" if node_type == "switch" else "value"

                # Clean up Boolean title wrappers to look premium
                clean_title = node_title
                if clean_title.startswith("Boolean (") and clean_title.endswith(")"):
                    clean_title = clean_title[9:-1]
                elif clean_title.startswith("Boolean "):
                    clean_title = clean_title[8:]
                
                current_val = state.style_workflow_overrides.get(node_id, {}).get(toggle_key, params.get(toggle_key))
                if not isinstance(current_val, bool):
                    current_val = False
                    
                border_color = "border-amber-400 bg-amber-50/10" if node_warnings else "border-slate-200"
                
                with ui.row().classes(f'w-full items-center justify-between p-2.5 bg-white border rounded text-xs {border_color}'):
                    with ui.row().classes('items-center gap-1.5'):
                        if node_warnings:
                            ui.icon('warning', size='xs', color='amber')
                        ui.label(f"{clean_title} (ID: {node_id})").classes('font-bold text-slate-700')
                    
                    with ui.row().classes('items-center gap-2'):
                        ui.switch(
                            value=current_val,
                            on_change=lambda e, nid=node_id, key=toggle_key: (update_override_state(nid, key, bool(e.value)), render_workflow_overrides_ui.refresh())
                        ).props('dense size=sm')
                        
                        ui.button(
                            icon='save',
                            on_click=lambda nid=node_id, key=toggle_key, val=current_val: save_default_to_workflow(state.style_selected_workflow, nid, key, val)
                        ).props('flat round size=sm').classes('text-blue-600').tooltip("Save default state to workflow file (.json)")
            else:
                # Apply visual feedback color and prefix icon labels
                if node_warnings:
                    border_color = "border-amber-400 bg-amber-50/10"
                    display_title = f"⚠️ {node_title} (ID: {node_id})"
                else:
                    border_color = "border-slate-200"
                    display_title = f"{node_title} (ID: {node_id})"
                    
                with ui.expansion(display_title).classes(f'w-full border rounded bg-white text-xs {border_color}') as exp:
                    exp.bind_value(expansion_states, node_id)
                    with ui.column().classes('w-full p-3 gap-3'):
                        # Render warning banners directly inside card if any
                        for warning in node_warnings:
                            with ui.row().classes('w-full items-center gap-2 bg-amber-50 text-amber-800 p-2 rounded border border-amber-200 text-[10px] font-semibold'):
                                ui.icon('warning', size='xs', color='amber')
                                ui.label(warning)

                        if node_type == "sampler":
                            current_steps = state.style_workflow_overrides.get(node_id, {}).get("steps", params["steps"])
                            current_cfg = state.style_workflow_overrides.get(node_id, {}).get("cfg", params["cfg"])
                            current_sampler = state.style_workflow_overrides.get(node_id, {}).get("sampler_name", params.get("sampler_name", "euler"))
                            current_scheduler = state.style_workflow_overrides.get(node_id, {}).get("scheduler", params.get("scheduler", "normal"))
                            
                            if isinstance(current_steps, (list, dict)): current_steps = 20
                            if isinstance(current_cfg, (list, dict)): current_cfg = 8.0
                            if isinstance(current_sampler, (list, dict)): current_sampler = "euler"
                            if isinstance(current_scheduler, (list, dict)): current_scheduler = "normal"

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Steps",
                                    value=current_steps,
                                    min=1, max=150, step=1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "steps", int(e.value) if e.value is not None else None)
                                ).classes('flex-1')
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_steps: save_default_to_workflow(state.style_selected_workflow, nid, "steps", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default steps to workflow file (.json)")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="CFG Scale",
                                    value=current_cfg,
                                    min=0.0, max=30.0, step=0.1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "cfg", e.value)
                                ).classes('flex-1')
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_cfg: save_default_to_workflow(state.style_selected_workflow, nid, "cfg", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default CFG to workflow file (.json)")

                            # Sampler Dropdown with API lookup (Live filter enabled)
                            comfy_sampler_key = f"{node_id}:sampler_name"
                            if comfy_sampler_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_sampler_key],
                                        value=current_sampler if current_sampler in comfy_options_cache[comfy_sampler_key] else None,
                                        label="Sampler Name",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "sampler_name", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_sampler: save_default_to_workflow(state.style_selected_workflow, nid, "sampler_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default sampler name to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="Sampler Name",
                                        value=current_sampler,
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "sampler_name", e.value)
                                    ).classes('flex-1')
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_sampler: save_default_to_workflow(state.style_selected_workflow, nid, "sampler_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default sampler name to workflow file (.json)")

                            # Scheduler Dropdown with API lookup (Live filter enabled)
                            comfy_scheduler_key = f"{node_id}:scheduler"
                            if comfy_scheduler_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_scheduler_key],
                                        value=current_scheduler if current_scheduler in comfy_options_cache[comfy_scheduler_key] else None,
                                        label="Scheduler",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "scheduler", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_scheduler: save_default_to_workflow(state.style_selected_workflow, nid, "scheduler", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default scheduler to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="Scheduler",
                                        value=current_scheduler,
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "scheduler", e.value)
                                    ).classes('flex-1')
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_scheduler: save_default_to_workflow(state.style_selected_workflow, nid, "scheduler", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default scheduler to workflow file (.json)")

                        elif node_type == "basic_scheduler":
                            current_steps = state.style_workflow_overrides.get(node_id, {}).get("steps", params["steps"])
                            current_scheduler = state.style_workflow_overrides.get(node_id, {}).get("scheduler", params.get("scheduler", "normal"))
                            current_denoise = state.style_workflow_overrides.get(node_id, {}).get("denoise", params.get("denoise", 1.0))
                            
                            if isinstance(current_steps, (list, dict)): current_steps = 10
                            if isinstance(current_scheduler, (list, dict)): current_scheduler = "normal"
                            if isinstance(current_denoise, (list, dict)): current_denoise = 1.0

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Steps",
                                    value=current_steps,
                                    min=1, max=150, step=1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "steps", int(e.value) if e.value is not None else None)
                                ).classes('flex-1')
                                
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_steps: save_default_to_workflow(state.style_selected_workflow, nid, "steps", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default steps to workflow file (.json)")

                            comfy_scheduler_key = f"{node_id}:scheduler"
                            if comfy_scheduler_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_scheduler_key],
                                        value=current_scheduler if current_scheduler in comfy_options_cache[comfy_scheduler_key] else None,
                                        label="Scheduler",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "scheduler", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_scheduler: save_default_to_workflow(state.style_selected_workflow, nid, "scheduler", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default scheduler to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="Scheduler",
                                        value=current_scheduler,
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "scheduler", e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_scheduler: save_default_to_workflow(state.style_selected_workflow, nid, "scheduler", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default scheduler to workflow file (.json)")
                                    
                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Denoise Factor",
                                    value=current_denoise,
                                    min=0.0, max=1.0, step=0.05,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "denoise", e.value)
                                ).classes('flex-1')
                                
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_denoise: save_default_to_workflow(state.style_selected_workflow, nid, "denoise", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default denoise to workflow file (.json)")

                        elif node_type == "sampler_select":
                            current_sampler = state.style_workflow_overrides.get(node_id, {}).get("sampler_name", params.get("sampler_name", "euler"))
                            if isinstance(current_sampler, (list, dict)): current_sampler = "euler"

                            comfy_sampler_key = f"{node_id}:sampler_name"
                            if comfy_sampler_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_sampler_key],
                                        value=current_sampler if current_sampler in comfy_options_cache[comfy_sampler_key] else None,
                                        label="Sampler Name",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "sampler_name", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_sampler: save_default_to_workflow(state.style_selected_workflow, nid, "sampler_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default sampler name to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="Sampler Name",
                                        value=current_sampler,
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "sampler_name", e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_sampler: save_default_to_workflow(state.style_selected_workflow, nid, "sampler_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default sampler name to workflow file (.json)")

                        elif node_type == "custom_sampler":
                            current_cfg = state.style_workflow_overrides.get(node_id, {}).get("cfg", params["cfg"])
                            if isinstance(current_cfg, (list, dict)): current_cfg = 8.0

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="CFG Scale",
                                    value=current_cfg,
                                    min=0.0, max=30.0, step=0.1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "cfg", e.value)
                                ).classes('flex-1')
                                
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_cfg: save_default_to_workflow(state.style_selected_workflow, nid, "cfg", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default CFG to workflow file (.json)")

                        elif node_type == "resolution":
                            current_width = state.style_workflow_overrides.get(node_id, {}).get("width", params["width"])
                            current_height = state.style_workflow_overrides.get(node_id, {}).get("height", params["height"])
                            
                            if isinstance(current_width, (list, dict)): current_width = 512
                            if isinstance(current_height, (list, dict)): current_height = 512

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Width",
                                    value=current_width,
                                    min=128, max=4096, step=64,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "width", int(e.value) if e.value is not None else None)
                                ).classes('flex-1')
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_width: save_default_to_workflow(state.style_selected_workflow, nid, "width", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default width to workflow file (.json)")
                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Height",
                                    value=current_height,
                                    min=128, max=4096, step=64,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "height", int(e.value) if e.value is not None else None)
                                ).classes('flex-1')
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_height: save_default_to_workflow(state.style_selected_workflow, nid, "height", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default height to workflow file (.json)")
                            
                        elif node_type == "resolution_selector":
                            current_ratio = state.style_workflow_overrides.get(node_id, {}).get("aspect_ratio", params["aspect_ratio"])
                            current_mp = state.style_workflow_overrides.get(node_id, {}).get("megapixels", params["megapixels"])
                            current_mult = state.style_workflow_overrides.get(node_id, {}).get("multiple", params["multiple"])

                            if isinstance(current_ratio, (list, dict)): current_ratio = "1:1 (Square)"
                            if isinstance(current_mp, (list, dict)): current_mp = 1.0
                            if isinstance(current_mult, (list, dict)): current_mult = 8

                            comfy_ratio_key = f"{node_id}:aspect_ratio"
                            if comfy_ratio_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_ratio_key],
                                        value=current_ratio if current_ratio in comfy_options_cache[comfy_ratio_key] else None,
                                        label="Aspect Ratio",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "aspect_ratio", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_ratio: save_default_to_workflow(state.style_selected_workflow, nid, "aspect_ratio", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default aspect ratio to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="Aspect Ratio",
                                        value=str(current_ratio),
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "aspect_ratio", e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_ratio: save_default_to_workflow(state.style_selected_workflow, nid, "aspect_ratio", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default aspect ratio to workflow file (.json)")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Megapixels",
                                    value=current_mp,
                                    step=0.1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "megapixels", e.value)
                                ).classes('flex-1')
                                
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_mp: save_default_to_workflow(state.style_selected_workflow, nid, "megapixels", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default megapixels to workflow file (.json)")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Multiple",
                                    value=current_mult,
                                    min=1, max=64, step=1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "multiple", int(e.value) if e.value is not None else None)
                                ).classes('flex-1')
                                
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_mult: save_default_to_workflow(state.style_selected_workflow, nid, "multiple", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default multiple to workflow file (.json)")

                        elif node_type == "skip_layer_guidance":
                            current_single = state.style_workflow_overrides.get(node_id, {}).get("single_layers", params.get("single_layers", ""))
                            current_double = state.style_workflow_overrides.get(node_id, {}).get("double_layers", params.get("double_layers", ""))
                            current_start = state.style_workflow_overrides.get(node_id, {}).get("start_percent", params.get("start_percent", 0.0))
                            current_end = state.style_workflow_overrides.get(node_id, {}).get("end_percent", params.get("end_percent", 0.5))

                            if isinstance(current_single, (list, dict)): current_single = ""
                            if isinstance(current_double, (list, dict)): current_double = ""
                            if isinstance(current_start, (list, dict)): current_start = 0.0
                            if isinstance(current_end, (list, dict)): current_end = 0.5

                            # The guidance node is inert unless the switch feeding the
                            # sampler is on, so say which switch that is instead of
                            # leaving the sliders looking broken.
                            gate_id = params.get("gate_node", "")
                            gate_on = False
                            if gate_id:
                                gate_default = state.style_discovered_params.get(gate_id, {}).get("params", {}).get("switch", False)
                                gate_on = bool(state.style_workflow_overrides.get(gate_id, {}).get("switch", gate_default))

                            ui.label(
                                "Perturbs the listed transformer blocks on the conditional pass "
                                "and re-applies them as guidance. Layer indices are comma-separated; "
                                "leave Double Layers empty for a single-layer pass."
                            ).classes('text-[10px] leading-snug text-slate-500')

                            if gate_id:
                                if gate_on:
                                    with ui.row().classes('w-full items-center gap-1.5 p-2 bg-emerald-50 border border-emerald-200 rounded text-[10px] font-semibold text-emerald-800'):
                                        ui.icon('bolt', size='xs', color='emerald')
                                        ui.label(f"Active — switch {gate_id} is on.")
                                else:
                                    with ui.row().classes('w-full items-center gap-1.5 p-2 bg-amber-50 border border-amber-200 rounded text-[10px] font-semibold text-amber-800'):
                                        ui.icon('warning', size='xs', color='amber')
                                        ui.label(f"Inert until switch {gate_id} is turned on above.")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.input(
                                    label="Single Layers",
                                    value=str(current_single),
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "single_layers", e.value)
                                ).classes('flex-1')

                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_single: save_default_to_workflow(state.style_selected_workflow, nid, "single_layers", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default single layers to workflow file (.json)")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.input(
                                    label="Double Layers",
                                    value=str(current_double),
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "double_layers", e.value)
                                ).classes('flex-1')

                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_double: save_default_to_workflow(state.style_selected_workflow, nid, "double_layers", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default double layers to workflow file (.json)")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Start Percent",
                                    value=current_start,
                                    min=0.0, max=1.0, step=0.05,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "start_percent", e.value)
                                ).classes('flex-1')

                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_start: save_default_to_workflow(state.style_selected_workflow, nid, "start_percent", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default start percent to workflow file (.json)")

                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="End Percent",
                                    value=current_end,
                                    min=0.0, max=1.0, step=0.05,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "end_percent", e.value)
                                ).classes('flex-1')

                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_end: save_default_to_workflow(state.style_selected_workflow, nid, "end_percent", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default end percent to workflow file (.json)")

                        elif node_type == "lora_loader":
                            current_lora_name = state.style_workflow_overrides.get(node_id, {}).get("lora_name", params["lora_name"])
                            current_strength_model = state.style_workflow_overrides.get(node_id, {}).get("strength_model", params["strength_model"])
                            
                            if isinstance(current_lora_name, (list, dict)): current_lora_name = ""
                            if isinstance(current_strength_model, (list, dict)): current_strength_model = 1.0

                            # Render ComfyUI dropdown alongside the visual palette chooser button (Live filter enabled)
                            comfy_lora_key = f"{node_id}:lora_name"
                            if comfy_lora_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_lora_key],
                                        value=current_lora_name if current_lora_name in comfy_options_cache[comfy_lora_key] else None,
                                        label="Select LoRA",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "lora_name", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_lora_name: save_default_to_workflow(state.style_selected_workflow, nid, "lora_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default LoRA name inside workflow file (.json)")
                                    
                                    ui.button(
                                        icon="palette",
                                        on_click=lambda nid=node_id: open_lora_chooser_modal(nid)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Open Visual LoRA Chooser")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="LoRA Filename",
                                        value=current_lora_name,
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "lora_name", e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_lora_name: save_default_to_workflow(state.style_selected_workflow, nid, "lora_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default LoRA name inside workflow file (.json)")
                                    
                                    ui.button(
                                        icon="palette",
                                        on_click=lambda nid=node_id: open_lora_chooser_modal(nid)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Open Visual LoRA Chooser")
                            
                            # Render triggers section if a benchmarked lora with
                            # real triggers is selected ("." means none).
                            active_bench = None
                            for item in associated_loras_list:
                                if item["lora_path"] == current_lora_name:
                                    active_bench = item
                                    break

                            bench_triggers = (active_bench.get("triggers") or "").strip() if active_bench else ""
                            if bench_triggers and bench_triggers != ".":
                                triggers_text = bench_triggers
                                with ui.row().classes('w-full items-center justify-between p-2 bg-blue-50/50 rounded border border-blue-100 text-xs mt-1'):
                                    with ui.column().classes('gap-0 flex-1 min-w-0'):
                                        ui.label("Trigger Words:").classes('text-[9px] font-bold text-blue-400 uppercase')
                                        ui.label(triggers_text).classes('font-mono font-semibold text-blue-700 truncate w-full')
                                    
                                    with ui.row().classes('gap-1 flex-shrink-0'):
                                        ui.button(
                                            icon="content_copy",
                                            on_click=lambda t=triggers_text: (ui.clipboard.write(t), ui.notify("Trigger words copied to clipboard!", type="positive"))
                                        ).props('flat dense').classes('text-blue-600').tooltip("Copy triggers to clipboard")
                                        
                                        def add_triggers_to_suffix(t=triggers_text):
                                            fragment = swap_lora_triggers(node_id, current_lora_name, t)
                                            if fragment:
                                                ui.notify(
                                                    f"Set trigger words in the {ROLE_LABELS.get(state.style_active_role, 'style')} suffix!",
                                                    type="positive"
                                                )

                                        ui.button(
                                            icon="playlist_add",
                                            on_click=lambda: add_triggers_to_suffix()
                                        ).props('flat dense').classes('text-blue-600').tooltip("Insert trigger words into the Style Prompt Suffix")
                                        
                            with ui.row().classes('w-full items-end gap-2'):
                                ui.number(
                                    label="Strength",
                                    value=current_strength_model,
                                    min=0.0, max=2.0, step=0.1,
                                    on_change=lambda e, nid=node_id: update_override_state(nid, "strength_model", e.value)
                                ).classes('flex-1')
                                ui.button(
                                    icon='save',
                                    on_click=lambda nid=node_id, val=current_strength_model: save_default_to_workflow(state.style_selected_workflow, nid, "strength_model", val)
                                ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default LoRA strength to workflow file (.json)")

                        elif node_type == "model_loader":
                            param_key = params.get("model_param_key", "ckpt_name")
                            current_model_name = state.style_workflow_overrides.get(node_id, {}).get(param_key, params.get(param_key, ""))
                            
                            if isinstance(current_model_name, (list, dict)): current_model_name = ""

                            # Render ComfyUI dropdown alongside the save button (Live filter enabled)
                            comfy_key = f"{node_id}:{param_key}"
                            if comfy_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_key],
                                        value=current_model_name if current_model_name in comfy_options_cache[comfy_key] else None,
                                        label=f"Select Model ({param_key})",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id, pk=param_key: (update_override_state(nid, pk, e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, pk=param_key, val=current_model_name: save_default_to_workflow(state.style_selected_workflow, nid, pk, val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default model name to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label=f"Model Filename ({param_key})",
                                        value=current_model_name,
                                        on_change=lambda e, nid=node_id, pk=param_key: update_override_state(nid, pk, e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, pk=param_key, val=current_model_name: save_default_to_workflow(state.style_selected_workflow, nid, pk, val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default model name to workflow file (.json)")

                        elif node_type == "clip_loader":
                            param_key = params.get("clip_param_key", "clip_name")
                            current_clip_name = state.style_workflow_overrides.get(node_id, {}).get(param_key, params.get(param_key, ""))
                            
                            if isinstance(current_clip_name, (list, dict)): current_clip_name = ""

                            # Render ComfyUI dropdown alongside the save button (Live filter enabled)
                            comfy_key = f"{node_id}:{param_key}"
                            if comfy_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_key],
                                        value=current_clip_name if current_clip_name in comfy_options_cache[comfy_key] else None,
                                        label=f"Select CLIP Model ({param_key})",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id, pk=param_key: (update_override_state(nid, pk, e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, pk=param_key, val=current_clip_name: save_default_to_workflow(state.style_selected_workflow, nid, pk, val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default CLIP name to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label=f"CLIP Filename ({param_key})",
                                        value=current_clip_name,
                                        on_change=lambda e, nid=node_id, pk=param_key: update_override_state(nid, pk, e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, pk=param_key, val=current_clip_name: save_default_to_workflow(state.style_selected_workflow, nid, pk, val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default CLIP name to workflow file (.json)")

                        elif node_type == "vae_loader":
                            current_vae_name = state.style_workflow_overrides.get(node_id, {}).get("vae_name", params.get("vae_name", ""))
                            
                            if isinstance(current_vae_name, (list, dict)): current_vae_name = ""

                            # Render ComfyUI dropdown alongside the save button (Live filter enabled)
                            comfy_key = f"{node_id}:vae_name"
                            if comfy_key in comfy_options_cache:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.select(
                                        options=comfy_options_cache[comfy_key],
                                        value=current_vae_name if current_vae_name in comfy_options_cache[comfy_key] else None,
                                        label="Select VAE Model",
                                        with_input=True,
                                        on_change=lambda e, nid=node_id: (update_override_state(nid, "vae_name", e.value), render_workflow_overrides_ui.refresh())
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_vae_name: save_default_to_workflow(state.style_selected_workflow, nid, "vae_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default VAE name to workflow file (.json)")
                            else:
                                with ui.row().classes('w-full items-end gap-2'):
                                    ui.input(
                                        label="VAE Filename",
                                        value=current_vae_name,
                                        on_change=lambda e, nid=node_id: update_override_state(nid, "vae_name", e.value)
                                    ).classes('flex-1')
                                    
                                    ui.button(
                                        icon='save',
                                        on_click=lambda nid=node_id, val=current_vae_name: save_default_to_workflow(state.style_selected_workflow, nid, "vae_name", val)
                                    ).props('flat round size=md').classes('text-blue-600 mb-1').tooltip("Save default VAE name to workflow file (.json)")
                                                             
@ui.refreshable
def render_style_playground_cards(project_name: str = ""):
    if not state.style_test_prompts:
        # Evaluate if the book actually has source material on disk
        has_source = False
        if state.playground_book_selection:
            output_base = Path(get_setting("output_dir", "./output")).resolve()
            book_dir = output_base / project_name / state.playground_book_selection
            has_source = (book_dir / "transcript.txt").exists() or (book_dir / "prompts.csv").exists()
            
        if not has_source:
            with ui.column().classes('w-full items-center justify-center p-6 text-amber-600 border border-amber-300 border-dashed rounded-xl bg-amber-50/50 gap-2'):
                ui.icon('warning', size='md', color='amber')
                ui.label("Source Material Missing").classes('text-xs font-bold uppercase tracking-wider')
                ui.label("Transcripts or prompts are required to generate style test scenes. Please run Speech-to-Text Transcription first.").classes('text-[10px] text-center max-w-[240px] leading-normal text-slate-500')
        else:
            with ui.column().classes('w-full items-center justify-center p-6 text-slate-400 border border-dashed rounded-xl bg-slate-50'):
                ui.icon('brush', size='md', color='slate-300')
                ui.label("Visual Playground is empty. Use the controls to load test scenes.").classes('text-[10px] text-center max-w-[200px]')
        return

    with ui.column().classes('w-full gap-3'):
        for idx, item in enumerate(state.style_test_prompts):
            img_data = state.style_test_images[idx] if idx < len(state.style_test_images) else None
            
            is_dict = isinstance(item, dict)
            chapter = item.get("chapter", 1) if is_dict else 1
            shot_num = item.get("shot", idx + 1) if is_dict else idx + 1
            book_title = item.get("book", "Novel") if is_dict else "Novel"
            prompt_str = item.get("prompt", "") if is_dict else item
            quote = item.get("quote", "") if is_dict else ""
            seed = state.style_test_seeds[idx] if idx < len(state.style_test_seeds) else state.style_image_seed

            # The shot role this card renders with (freeform has none -> active role).
            card_role = style_library.normalize_role(
                item.get("shot_role") if is_dict else None
            ) if (is_dict and item.get("shot_role")) else style_library.normalize_role(state.style_active_role)

            if state.style_freeform_active:
                card_title = "Custom Prompt"
                full_title_header = f"Custom Prompt • Variant {idx + 1}"
            else:
                card_title = f"Ch {chapter}, Scene {shot_num}"
                full_title_header = f"{card_title} • {book_title}"

            with ui.card().classes('w-full border p-2.5 rounded-lg shadow-xs gap-2 bg-white'):
                with ui.row().classes('w-full justify-between items-center pb-1 border-b border-dashed'):
                    with ui.row().classes('items-center gap-1.5 min-w-0'):
                        ui.label(card_title).classes('text-[10px] font-black text-slate-700 uppercase')
                        ui.badge(
                            ROLE_LABELS.get(card_role, card_role),
                            color=_ROLE_BADGE_COLORS.get(card_role, "slate")
                        ).classes('text-[8px] font-bold') \
                         .tooltip('Shot type / style variant used for this render')
                    
                    # Clickable Interactive Seed Badge with native Material dice icon
                    with ui.badge(color="slate").classes('text-[9px] font-bold cursor-pointer hover:bg-slate-700 transition-all flex items-center gap-1') \
                            .on('click', lambda _, i=idx: regenerate_single_card(project_name, i)) \
                            .tooltip('Click to randomize seed and regenerate just this card!'):
                        ui.label(f"Seed: {seed}")
                        ui.icon("casino", size="11px")

                if img_data == "LOADING":
                    with ui.column().classes('w-full h-40 items-center justify-center bg-slate-50 rounded border border-dashed') \
                            .tooltip(prompt_str):
                        ui.spinner(size='sm', color='blue')
                        ui.label("Rendering...").classes('text-[8px] text-slate-400 mt-1')
                elif img_data:
                    ui.image(img_data).props('fit=contain').classes('w-full h-40 bg-slate-50 rounded border shadow-sm cursor-zoom-in hover:brightness-95 transition-all') \
                        .on('click', lambda _, img=img_data, title=full_title_header, p=prompt_str, q=quote, it=item: open_playground_image_modal(img, title, p, q, it)) \
                        .tooltip(prompt_str)
                elif state.style_playground_loading:
                    with ui.column().classes('w-full h-40 items-center justify-center bg-slate-50 rounded border border-dashed') \
                            .tooltip(prompt_str):
                        ui.spinner(size='sm', color='blue')
                        ui.label("Rendering batch...").classes('text-[8px] text-slate-400 mt-1')
                else:
                    # Allow clicking the empty placeholder to inspect the queued prompt before generation
                    with ui.column().classes('w-full h-40 items-center justify-center bg-slate-50 rounded border border-dashed text-slate-400 cursor-pointer') \
                            .on('click', lambda _, p=prompt_str, q=quote, it=item: open_playground_image_modal("", full_title_header, p, q, it)) \
                            .tooltip(prompt_str):
                        ui.icon('photo_library', size='sm', color='slate-300')
                        ui.label("Awaiting Style Gen").classes('text-[9px] font-semibold text-slate-500 mt-1')
                        ui.label("Click to see prompt details").classes('text-[8px] text-slate-400')


def _prompt_csv_candidates(project_name: str, book_name: str) -> List[Path]:
    return [
        Path(f"./output/{project_name}/{book_name}/prompts.csv"),
        Path(f"./output/{project_name}/{book_name}_prompts.csv"),
        Path(f"./output/{project_name}/{book_name}/{book_name}_prompts.csv"),
        Path(f"./output/{project_name}/{project_name}_prompts.csv"),
        Path(f"./output/{project_name}_prompts.csv"),
    ]


def _volume_prompts_csv(project_name: str, book_name: str) -> Optional[Path]:
    if not book_name:
        return None
    for path in _prompt_csv_candidates(project_name, book_name):
        if path.exists():
            return path
    return None


@ui.refreshable
def render_role_mode_select(project_name: str):
    """Shot-type source for the tester samples.

    Only roles actually present in the volume are offered; a legacy volume with
    no recorded shot roles offers just Current / Variety.
    """
    csv_path = _volume_prompts_csv(project_name, state.playground_book_selection)
    available = style_library.shot_roles_in_file(csv_path) if csv_path else []

    options = {
        "current": "Current (definition shot type)",
        "variety": "Variety (one per shot type)",
    }
    for role in available:
        options[role] = f"All {ROLE_LABELS.get(role, role)}"

    if state.style_test_role_mode not in options:
        state.style_test_role_mode = "variety"

    ui.select(
        options=options,
        label="Shot Types",
        value=state.style_test_role_mode,
        on_change=lambda e: (
            setattr(state, 'style_test_role_mode', e.value),
            draw_style_test_sample(project_name, state.playground_book_selection),
        )
    ).classes('w-56 bg-white').props('dense outlined').tooltip(
        'Which shot roles the sample scenes are drawn from. Each card previews its own role style.'
    )


def render_style_playground_tab(project, save_project_settings_cb=None):
    global contact_sheet_dialog_ref, lora_chooser_dialog_ref, playground_image_dialog_ref
    global freeform_prompt_dialog_ref
    global _active_project_name, _style_dirty_label, _editor_override_count_label
    global modal_title_label, modal_image_el, modal_no_image_placeholder, modal_prompt_label, modal_rendered_prompt_label, modal_quote_container, modal_quote_label, modal_download_btn

    _active_project_name = project.name
    
    # Query current volume listings inside database index
    with Session(engine) as session:
        books = session.exec(select(Book).where(Book.project_id == project.id)).all()
    book_names = [b.name for b in books]
    
    # Sync default selection
    if books and (not state.playground_book_selection or state.playground_book_selection not in book_names):
        state.playground_book_selection = books[0].name
        
    # Ensure style playground starts with a default test count of 4 images
    if not hasattr(state, 'style_chunk_count') or state.style_chunk_count is None:
        state.style_chunk_count = 4

    # Perform active state alignment checks
    sync_style_playground_state(project.name)

    # Make sure loras list is hydrated and Comfy choices start loading asynchronously
    load_associated_loras()
    if state.style_selected_workflow:
        _spawn_ui_task(async_load_comfy_and_lora_choices)

    # 75% Left Column (3fr), 25% Right Column (1fr) split
    with ui.grid(columns='3fr 1fr').classes('w-full gap-4 items-start'):
        
        # ==================== LEFT CONFIG PANEL (75%) ====================
        with ui.column().classes('w-full gap-4'):
            
            # ---------------- CARD 1: STYLE PLAYGROUND CONTROLS (Top) ----------------
            with ui.card().classes('w-full border p-4 shadow-sm bg-white gap-3'):
                with ui.row().classes('w-full items-center justify-between border-b pb-1.5'):
                    with ui.row().classes('items-center gap-1'):
                        ui.label('Style Playground Controls').classes('text-sm font-bold text-slate-800')
                        help_icon(
                            title="Playground Controls",
                            description="Configure sample limits and execute localized image render tests to evaluate art styles.",
                            additional_details=[
                                "• Source Volume: Pulls text passages from the designated volume.",
                                "• Casino (Dice): Selects entirely new random scene chunks.",
                                "• Shot Types: Which shot roles the samples are drawn from - the preview uses each card's own style."
                            ]
                        )
                    
                with ui.column().classes('w-full gap-2 p-3 bg-slate-50 rounded-lg border text-xs'):
                    with ui.row().classes('w-full items-center justify-between gap-3'):
                        # Volume Source Dropdown
                        ui.select(
                            options=book_names,
                            label="Source Volume",
                            on_change=lambda e: (
                                setattr(state, 'playground_book_selection', e.value),
                                render_role_mode_select.refresh(project.name),
                                draw_style_test_sample(project.name, e.value),
                            )
                        ).classes('flex-1 bg-white').props('dense outlined').bind_value(state, 'playground_book_selection')
                        
                        # Compact scenes count dropdown (replacing the giant slider)
                        ui.select(
                            options=[1, 2, 3, 4, 5, 6, 7, 8],
                            label="Test Count",
                            on_change=lambda e: (
                                setattr(state, 'style_chunk_count', int(e.value)) if e.value is not None else None, 
                                draw_style_test_sample(project.name, state.playground_book_selection)
                            )
                        ).classes('w-24 bg-white').props('dense outlined').bind_value(state, 'style_chunk_count')
                    
                    with ui.row().classes('w-full items-center justify-between gap-2'):
                        with ui.row().classes('gap-1 items-center'):
                            # Micro Dice button
                            ui.button(
                                icon='casino',
                                on_click=lambda: reroll_test_scenes(project.name, state.playground_book_selection)
                            ).props('flat dense').classes('text-slate-600').tooltip('Reroll Scenes (pull new random passages)')

                            render_role_mode_select(project.name)
                        
                        # Large prominent execution button - High visibility Positive Semantic Green
                        ui.button(
                            'Test Style Preset',
                            icon='bolt',
                            color='positive',
                            on_click=lambda: test_style_preset(project.name)
                        ).classes('font-bold text-xs h-9 px-5 shadow-sm') \
                         .bind_enabled_from(state, 'style_has_source_material') \
                         .tooltip('Submits all active prompts to ComfyUI for rendering')

            # ---------------- CARD 2: STYLE TEMPLATE & ENGINE DEFINITION ----------------
            with ui.card().classes('w-full border p-4 shadow-sm bg-white gap-4'):
                with ui.row().classes('w-full items-center justify-between border-b pb-1.5'):
                    with ui.row().classes('items-center gap-1'):
                        ui.label('Style & Workflow Definition').classes('text-sm font-bold text-slate-800')
                        help_icon(
                            title="Style & Workflow Definition",
                            description="A Style Set wraps prompt modifiers and engine overrides over a ComfyUI graph, per shot type.",
                            additional_details=[
                                "• Shot Type: Character is the base; every other shot inherits it unless overridden.",
                                "• Style Prompt Prefix: Applied to the beginning of every scene prompt.",
                                "• Style Prompt Suffix: Appended to the end of every scene prompt.",
                                "• Style Negative Prompt: Visual attributes and styles the generator must avoid.",
                                "• Save: Writes the base and all overrides into styles/<name>.json."
                            ]
                        )
                        ui.button(
                            icon='edit_note',
                            on_click=lambda: open_freeform_prompt_modal(project.name)
                        ).props('flat round dense size=sm').classes('text-slate-600').tooltip(
                            'Custom Prompt: render your own prompt text using the active workflow, node overrides, and LoRA selections'
                        )
                    
                # A. Style Set Library Loader & Saver (Streamlined Compact Bar)
                with ui.row().classes('w-full items-center justify-between gap-3 p-2 bg-slate-50 rounded border border-slate-200'):
                    with ui.column().classes('gap-0 flex-grow min-w-0'):
                        ui.label('Active Style Set').classes('text-[9px] font-bold text-slate-400 uppercase')
                        ui.label().classes('text-xs font-bold text-slate-800 truncate').bind_text_from(state, 'style_selected_preset')
                    ui.button(
                        'Browse', 
                        icon='photo_library', 
                        on_click=lambda: open_style_chooser_modal_globally()
                    ).classes('bg-blue-600 text-white text-[11px] h-8 font-semibold')
                    
                    # Save preset inputs inline
                    with ui.row().classes('items-center gap-1.5 flex-shrink-0'):
                        custom_style_name = ui.input(placeholder="Save Preset Name") \
                            .classes('w-36 text-xs bg-white').props('outlined dense') \
                            .bind_value(state, 'style_preset_save_name') \
                            .tooltip("Enter a name to save the Character base and all shot-type overrides as a reusable style set")
                        ui.button(
                            icon="save",
                            on_click=lambda: save_style_preset_by_name(custom_style_name.value)
                        ).props('flat round size=sm').classes('text-blue-600').tooltip("Save or overwrite this style set")
                    _style_dirty_label = ui.label(
                        "Unsaved changes" if style_is_dirty() else "Saved"
                    ).classes('text-[10px] text-slate-400 flex-shrink-0')

                # B. Shot-type selector + Prefix / Suffix / Negative editors
                with ui.column().classes('w-full gap-2'):
                    with ui.row().classes('w-full items-center gap-2'):
                        ui.select(
                            options={r: ROLE_LABELS[r] for r in style_library.ROLES},
                            label="Shot Type",
                            value=state.style_active_role,
                            on_change=lambda e: select_style_role(e.value)
                        ).classes('w-56 bg-white').props('outlined dense') \
                         .tooltip("Character is the base style. The other shot types inherit it unless you override a field.")
                        _editor_override_count_label = ui.label(
                            f"{len(state.style_role_overrides)} shot type(s) overridden"
                        ).classes('text-[10px] text-slate-400')

                    render_style_text_editor()
                    _sync_editor_highlight()

                # C. Engine & Parameters (Relocated Base Workflow JSON Selector & Dynamic Parameters)
                with ui.column().classes('w-full gap-3 border-t pt-3'):
                    ui.label('Engine & Workflow Settings').classes('text-[10px] font-bold text-slate-400 uppercase tracking-wider')
                    
                    # Relocated Base Workflow Selector
                    available_workflows = list_available_workflows()
                    if not state.style_selected_workflow or state.style_selected_workflow not in available_workflows:
                        if available_workflows:
                            state.style_selected_workflow = available_workflows[0]
                            handle_style_workflow_change(available_workflows[0], clear_overrides=False)
                            
                    ui.select(
                        options=available_workflows,
                        label="ComfyUI Base Workflow (.json)",
                        on_change=lambda e: handle_style_workflow_change(e.value)
                    ).classes('w-full text-xs').bind_value(state, 'style_selected_workflow')
                    
                    # Dynamic Node Parameter Sliders/Dropdowns Drawer
                    render_workflow_overrides_ui()
            
            
        # ==================== RIGHT IMAGE FEED & TOOLKIT (25%) ====================
        with ui.column().classes('w-full gap-4'):
            
            # 1. AI Toolkit Panel (Optimized for 25% stacked column layout)
            with ui.card().classes('w-full border p-3.5 shadow-sm bg-white gap-2.5'):
                with ui.row().classes('w-full items-center justify-between'):
                    with ui.row().classes('items-center gap-1.5'):
                        ui.icon('smart_toy', color='blue', size='xs')
                        ui.label('AI Toolkit').classes('text-[10px] font-black text-slate-500 uppercase tracking-wide')
                    help_icon(
                        title="AI Companion Toolkit",
                        description="Copy formatted prompts and settings for external LLM troubleshooting or use the contact sheet generator to create a visual reference for prompt tuning.",
                        additional_details=[
                            "• Copy LLM Primer: Generates a complete system prompt with style rules and active scene data for ChatGPT/Claude.",
                            "• Copy Prompt Pack: Grabs only raw formatted prompt outputs.",
                            "• Contact Sheet: Combines grid coordinates onto one image. Right-click to copy and paste directly into an LLM window."
                        ]
                    )
                
                with ui.column().classes('w-full gap-2'):
                    ui.button(
                        'Copy LLM Primer',
                        icon='psychology',
                        on_click=lambda: copy_style_primer_to_clipboard(project.name)
                    ).classes('w-full bg-slate-700 hover:bg-slate-800 text-white text-[11px] font-semibold h-8') \
                     .tooltip('Copy visual settings & prompts formatted for external ChatGPT/Ollama troubleshooting')

                    ui.button(
                        'Copy Prompt Pack',
                        icon='content_copy',
                        on_click=lambda: copy_style_settings_to_clipboard(project.name)
                    ).classes('w-full bg-slate-700 hover:bg-slate-800 text-white text-[11px] font-semibold h-8') \
                     .bind_enabled_from(state, 'style_has_source_material')

                    ui.separator()
                    
                    with ui.row().classes('w-full items-center gap-1.5 flex-nowrap'):
                        ui.input(
                            placeholder='Overlay text...'
                        ).classes('flex-grow text-xs bg-white').props('outlined dense').bind_value(state, 'style_contact_sheet_overlay') \
                         .tooltip('Text printed onto bottom-center of generated contact sheets')

                        ui.button(
                            icon='grid_view',
                            on_click=open_contact_sheet_modal
                        ).classes('bg-indigo-600 hover:bg-indigo-700 text-white h-8 w-10 flex-shrink-0') \
                         .tooltip('Stitch completed renderings into a numbered contact sheet') \
                         .bind_enabled_from(state, 'style_has_source_material')
            
            # 2. Rendered Cards Vertical Stack
            render_style_playground_cards(project.name)

    # Declare Dialog Overlays inside workspace hierarchy
    with ui.dialog() as contact_sheet_dialog:
        with ui.card().classes('w-full max-w-4xl p-6 rounded-xl gap-4 bg-white'):
            with ui.row().classes('w-full justify-between items-center pb-2 border-b'):
                with ui.column().classes('gap-0'):
                    ui.label('Generated AI Contact Sheet').classes('text-base font-bold text-slate-800')
                    ui.label('Grid coordinate labels (1, 2...) are stamped on the image. Perfect for sending to LLMs.').classes('text-xs text-slate-500')
                ui.button(
                    'Download Contact Sheet',
                    icon='download',
                    on_click=download_contact_sheet
                ).classes('bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-semibold h-9')
            
            render_contact_sheet_preview(contact_sheet_base64)
            
            with ui.row().classes('w-full justify-between items-center pt-2 border-t text-[10px] text-slate-400'):
                ui.label('Tip: Right-click the image to copy it directly, or click Download.')
                ui.button('Close', on_click=contact_sheet_dialog.close).classes('bg-slate-700 hover:bg-slate-800 text-white text-xs')

    with ui.dialog() as lora_chooser_dialog:
        with ui.card().classes('w-full max-w-4xl p-5 rounded-xl gap-4 bg-white'):
            with ui.row().classes('w-full justify-between items-center pb-1 border-b'):
                with ui.column().classes('gap-0'):
                    ui.label('Visual LoRA Chooser').classes('text-base font-bold text-slate-800')
                    ui.label('Select benchmarked LoRAs to preview styling and automatically configure strength and trigger words.').classes('text-xs text-slate-500')
                ui.button(icon='close', on_click=lora_chooser_dialog.close).props('flat round size=sm').classes('text-slate-400')
                
            render_lora_chooser_content()

    # --- Freeform "Custom Prompt" Dialog ---
    with ui.dialog() as freeform_prompt_dialog:
        with ui.card().classes('w-full max-w-2xl p-5 rounded-xl gap-4 bg-white'):
            with ui.row().classes('w-full justify-between items-center pb-1 border-b'):
                with ui.column().classes('gap-0'):
                    ui.label('Custom Prompt').classes('text-base font-bold text-slate-800')
                    ui.label('Render your own prompt through the active workflow, node overrides, and LoRAs.').classes('text-xs text-slate-500')
                ui.button(icon='close', on_click=freeform_prompt_dialog.close).props('flat round size=sm').classes('text-slate-400')

            ui.textarea(
                label="Image Prompt"
            ).classes('w-full text-xs').props('outlined autogrow').bind_value(state, 'style_freeform_prompt') \
             .tooltip("Hand-written prompt text. Bypasses prompts.csv entirely.")

            with ui.row().classes('w-full items-center justify-between gap-4 flex-wrap'):
                ui.switch(
                    'Apply Style Prefix & Suffix',
                    value=state.style_freeform_use_style_modifiers,
                    on_change=lambda e: setattr(state, 'style_freeform_use_style_modifiers', e.value)
                ).classes('text-xs font-semibold').tooltip(
                    "Off by default: renders your prompt on its own. Turn on to prepend/append the active style's prefix and suffix."
                )

                with ui.row().classes('items-center gap-2'):
                    ui.label('Images').classes('text-xs font-bold text-slate-700')
                    ui.number(
                        min=1, max=4, step=1
                    ).classes('w-20 text-xs').props('outlined dense').bind_value(state, 'style_freeform_batch_size') \
                     .tooltip("1 to 4. Each image is rendered with a new random seed.")

            ui.separator()

            with ui.row().classes('w-full justify-end gap-2 border-t pt-2'):
                ui.label('Results appear in the preview thumbnails below.').classes('text-[10px] text-slate-400 mr-auto self-center')
                ui.button('Cancel', on_click=freeform_prompt_dialog.close).classes('text-xs text-slate-600')
                ui.button(
                    'Render',
                    icon='play_arrow',
                    on_click=lambda: _spawn_ui_task(execute_style_freeform_batch, project.name)
                ).classes('bg-blue-600 text-white text-xs font-bold')

    # Create the static, persistent modal structure once
    with ui.dialog() as playground_image_dialog:
        with ui.card().classes('w-full max-w-5xl p-5 rounded-xl gap-4 bg-white h-[85vh] flex flex-col'):
            with ui.row().classes('w-full justify-between items-center border-b pb-2 flex-shrink-0'):
                modal_title_label = ui.label("Preview").classes('text-base font-bold text-slate-800')
                with ui.row().classes('items-center gap-1'):
                    modal_download_btn = ui.button(icon='download').props('flat round dense').classes('text-slate-600').tooltip('Download Full Resolution')
                    ui.button(icon='close', on_click=playground_image_dialog.close).props('flat round dense').classes('text-slate-400')
            
            with ui.row().classes('w-full flex-1 min-h-0 gap-4 flex-nowrap items-stretch'):
                # Left Column: Image Viewport
                with ui.column().classes('flex-grow flex-1 h-full items-center justify-center bg-slate-50 border rounded-lg overflow-hidden relative'):
                    modal_image_el = ui.image("").props('fit=contain').classes('w-full h-full max-h-[70vh]')
                    
                    with ui.column().classes('w-full h-full items-center justify-center text-slate-400') as modal_no_image_placeholder:
                        ui.icon('photo_library', size='lg', color='slate-300')
                        ui.label("Rendering not yet completed.").classes('text-xs mt-1')
                
                # Right Column: Metadata Panel
                with ui.column().classes('w-80 md:w-96 flex-shrink-0 h-full overflow-y-auto gap-4 p-1'):
                    with ui.column().classes('w-full gap-2.5 bg-slate-50 p-4 rounded-lg border text-xs'):
                        ui.label("EXTRACTED IMAGE PROMPT").classes('text-[10px] font-black text-slate-400 uppercase tracking-wider')
                        modal_prompt_label = ui.label("").classes('font-semibold text-slate-700 leading-normal')
                        
                        ui.separator()
                        ui.label("RENDERED IMAGE PROMPT").classes('text-[10px] font-black text-blue-500 uppercase tracking-wider')
                        modal_rendered_prompt_label = ui.label("").classes('font-mono font-semibold text-blue-800 leading-normal bg-blue-50/30 p-2 rounded border border-blue-100')
                        
                        with ui.column().classes('w-full gap-2') as modal_quote_container:
                            ui.separator()
                            ui.label("SOURCE AUDIO QUOTE").classes('text-[10px] font-black text-slate-400 uppercase tracking-wider')
                            modal_quote_label = ui.label("").classes('italic text-slate-600 leading-normal')

    contact_sheet_dialog_ref = contact_sheet_dialog
    lora_chooser_dialog_ref = lora_chooser_dialog
    playground_image_dialog_ref = playground_image_dialog
    freeform_prompt_dialog_ref = freeform_prompt_dialog