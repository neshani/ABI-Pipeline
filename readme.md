# ABI-Pipeline

<p align="center">
  <img src="docs/screenshots/hero.png" alt="An illustration of a woman in a blue cloak and a white-haired man in a patched cloak bowing to each other on a wooden bridge, with a line of narration along the bottom" width="780">
</p>

ABI-Pipeline (Audiobooks Illuminated Pipeline) is a local tool for illustrating books. It takes an audiobook, an EPUB, or a plain-text file and produces an ordered set of illustrations: one image for each passage of the story, matched to the text and, for audiobooks, timed to the narration.

I built it to illustrate the books in my own audiobook library, and I am sharing it in case it is useful for yours. It does not generate text or images on its own. It works with tools you already run: a local or remote LLM host, ComfyUI, and, for audiobooks, a transcription engine. What it adds is the glue between them: splitting the book into shots, keeping art style and characters consistent from scene to scene, rendering the images in order, and packaging the result for playback.

<p align="center">
  <img src="docs/screenshots/gallery-comic.png" alt="A comic-style illustration of a crowned, one-eyed orange cat looming over a sleeping woman, with the line: She sniffed at the corpse." width="270">
  <img src="docs/screenshots/gallery-noir.png" alt="A mid-century painted illustration of a woman in a fur coat against a city skyline, with the line: She looked beautiful and serene in her mink coat." width="270">
  <img src="docs/screenshots/gallery-survivalist.png" alt="A sepia ink illustration of a girl and a man inside a hide-and-thatch hut, captioned with the paragraph describing what is inside the hut." width="270">
</p>

*One illustration from each of four different books, including the one at the top. All four came out of the same pipeline, each in whatever style the book was set up with.*

> **Video walkthrough**: a new tutorial is being recorded. Until it is ready, the earlier 6-minute overview is at https://www.youtube.com/watch?v=YebKRFvwqj8.

## What ABI-Pipeline does

Every book goes through the same sequence of steps.

1. **Transcribe.** Audiobooks are transcribed to text and aligned against the audio, so each chapter, quote and image can be placed at its point in the recording. EPUB and text imports skip this step; you review and clean up the text instead.

2. **Generate prompts.** The text is divided into chapters and then into shots, each one a scene-sized passage. An LLM reads each shot and writes two things: the line of narration it illustrates (the target quote), and a description of what should be depicted (who is present, what they are doing, and where they are). It is asked for content only, with no art style.

3. **Generate images.** For each shot, the scene description is combined with the project's art style and the visual description of every character in the scene at that point in the story. The result is sent to ComfyUI. Because the style is applied at render time, a project's whole look can be changed without regenerating prompts. Because characters are described from a timeline, their appearance stays consistent from scene to scene and can change over the book as their clothing, injuries or age do. Images are rendered in order and can be reviewed, deleted, or given a new prompt one at a time.

4. **Package.** The optional OIS Packager bundles the images, timing and metadata into an illumination pack in the [Open Illuminations Standard](https://github.com/neshani/open-illuminations-standard) format, which the Audiobooks Illuminated players for [desktop](https://audiobooksilluminated.com) and [Android](https://play.google.com/store/apps/details?id=com.audiobooksilluminated) open directly. For audiobooks, each image is timed to the quote it illustrates, so the picture changes as the narration reaches it, and the player animates the stills with a slow pan and zoom (a Ken Burns effect).

## Core concepts

A few ideas explain most of how the pipeline behaves. After these, the rest of the README is setup and the order of operations.

### 1. It orchestrates, it doesn't generate

ABI-Pipeline has no image model and no language model of its own. The work is done by tools you choose and run: an OpenAI-compatible LLM host, a ComfyUI instance with a workflow of your own, and, for audiobooks, a transcription engine. (The one thing the app can install locally is an optional transcription engine.)

The pipeline is the glue between those tools and the book. It handles the parts none of them does on its own: dividing the text into shots, assembling prompts that stay consistent across a long novel, resolving characters at the right point in the story, rendering images in order, and packaging the result. Since the engines are separate processes, they can run on other machines on your network while the pipeline itself needs very little.

### 2. Shots are the unit of the book

Every book is divided into chapters, and each chapter is divided into **shots**. One shot is one illustration, usually one scene-sized passage of text. Every stage, file and screen in the pipeline uses the same address for a point in the book: `(chapter, shot)`.

A shot holds the passage it came from (its **quote**), a description of what should be drawn, and, once rendered, the image itself. In the workspace viewer you can step through the finished book one shot at a time, approve or delete an image, edit a prompt that missed the mark, and rerender just that shot.

<p align="center">
  <img src="docs/screenshots/shot-review.png" alt="The shot review viewer: an illustration on the left, and on the right the chapter and scene, shot type, scene characters, target narration quote and tagged visual prompt" width="780">
</p>

*One shot in the review viewer: the illustration, the chapter and scene it belongs to, the characters in the scene, the narration quote, and the tagged prompt that produced it.*

### 3. Prompts are compiled, not written

The language model never writes the prompt that goes to the image generator. It writes only the *scene* (who is doing what, and where) and names characters inside that text as bracketed tags, like `[Moiraine]`. Everything else is filled in at render time from where the shot sits in the book:

- the project's **style**: a prefix and an optional suffix, written once and applied to every shot (plus a separate negative prompt);
- each **character's** description, resolved for that exact position in the story.

Because scene and style never mix, you can change a project's art style from ink-wash to oil painting and every shot changes with it, without regenerating a single prompt.

<p align="center">
  <img src="docs/diagrams/compiled-prompt.svg" alt="How a shot's prompt is compiled: a blue style prefix, two green character profiles and an amber scene prompt with bracketed tags combine into the single positive prompt sent to ComfyUI" width="860">
</p>

*The prompt for the shot above, from parts to prompt. Blue text comes from the style, green from the characters at this point in the story, and amber from the LLM's scene prompt. A character's description is inserted once per prompt; later mentions of the same character keep just the name. A suffix is optional, and this style has none.*

### 4. Characters are profiles with a timeline

A character needs to look like the same person in every shot. Each character has a visual profile: sex, age, species, hair, eyes, build, face, distinguishing marks, attire, carried items. None of it is assumed to stay the same, because a character changes clothes, ages, or gets injured. A profile is therefore not one snapshot; each trait has a base value plus change points along `(book, chapter, shot)`. When a prompt tags `[Moiraine]`, the renderer resolves what she looks like *at that shot* and compiles only that.

Building profiles by hand for a large cast takes time, so the Characters tab can look a character up for you, from a reference file, a wiki, the web, or the book text itself, and offers what it finds for you to pick from. Nothing is saved until you confirm it, and a lookup never silently overwrites a value you chose.

<p align="center">
  <img src="docs/screenshots/clothing-finder.png" alt="The Find Clothing dialog for Moiraine at chapter 3, shot 9, listing candidate clothing descriptions found in nearby text, with a Store attire button" width="600">
</p>

*Find Clothing for one character at a chosen position in the book. Attire belongs to the position rather than the profile, so the look you keep is stored as a change point at that spot and holds until the next change. The same base-plus-change-points idea applies to every trait.*

### 5. Files on disk are the record

Everything a project produces lives in an ordinary folder under `output/<project>/`, not inside the app. Illustrations are PNGs named by chapter and shot; the quotes, prompts and timing for each book sit beside them in `prompts.csv`; the cast is written out to `characters.json` in the project folder.

Rendering resumes by looking at which images already exist: delete an image and rerun, and only that shot is rendered again. The finished book is not locked inside the pipeline's database. The output folder can be backed up, inspected, or used in other tools.

## Requirements

- **Operating system:** Windows or Linux. Setup scripts are included for both. On other systems you can run it in your own Python environment.
- **Python:** 3.10 or newer.
- **LLM host:** any OpenAI-compatible API server, local or remote (Ollama, LM Studio, llama-server and similar).
- **ComfyUI:** a running instance reachable on its API port (default 8188), local or remote.
- **Transcription (audiobooks only):** optional. Either the separate [ABI-Subtitles](https://audiobooksilluminated.com/downloads/) app, or the built-in Parakeet ONNX / Faster-Whisper engines. EPUB and text projects need none of this.
- **Hardware:** a GPU helps if the engines run on the same machine. A fully local setup (pipeline, transcription, LLM and ComfyUI on one PC) is developed and tested on an NVIDIA RTX 3090 with 24 GB of VRAM. If the LLM and ComfyUI run on other machines, the pipeline itself needs very little.

## Install and run

Clone the repository:

```bash
git clone https://github.com/neshani/ABI-Pipeline
cd ABI-Pipeline
```

Run the setup script for your system:

```cmd
setup.bat
```

```bash
chmod +x setup.sh
./setup.sh
```

The setup script creates a Python virtual environment in `.venv` inside the project folder and installs the requirements there. It asks for confirmation first and shows the location and approximate size (under 400 MB). When it finishes it offers to launch the app. On later runs, start it with `start.bat` on Windows or `start.sh` on Linux.

Open http://127.0.0.1:8910 in a browser. The port is printed in the console at startup. To change it, go to **Settings → Web Interface** and restart the app.

**Custom environments.** If you manage Python environments yourself (conda, for example), skip the setup scripts: activate your environment, run `pip install -r requirements.txt`, and start with `python main.py`. The start scripts are tied to the local `.venv` folder.

**Uninstalling.** Everything ABI-Pipeline creates (`.venv`, the database, output folders, downloaded model weights, workflows and styles) stays inside the project folder. Deleting the folder removes it, and no packages are installed globally.

## First launch

The first time the app opens, a four-step setup wizard appears. It can be reopened later from the tools menu with **Rerun Setup Wizard**.

1. **Transcription.** Choose ABI-Subtitles (a separate GPU app, the fastest option), the built-in Parakeet ONNX or Faster-Whisper engine (with a GPU/CUDA or CPU target), or **Text Only** to skip transcription entirely. Built-in engines download their packages and model weights here. If you install one, restart the app before starting any transcription.
2. **LLM host.** The wizard scans common local ports for Ollama, LM Studio or llama-server. Pick a detected host, or type the API URL and scan for models, then select the model you want to use.
3. **ComfyUI.** Set the ComfyUI folder path (used by the launch button in the top bar) and its API URL. Choose any starter workflows to unpack into `./workflows/`: SDXL Base, SDXL + LoRA, Z-Image Turbo, Z-Image Turbo + LoRA, Anima + LoRA, and MOSS-Image + 2 LoRAs. Starter workflows reference the checkpoint and LoRA filenames they were built with. If your installed files have different names, point the workflow at yours under **Style & Workflows** or edit the JSON.
4. **Summary.** Review the choices and complete setup.

<p align="center">
  <img src="docs/screenshots/setup-wizard.png" alt="Step 1 of the ABI-Pipeline Setup Wizard: choose a transcription strategy, with ABI-Subtitles, Parakeet ONNX, Faster-Whisper and Text Only shown" width="620">
</p>

*Step 1 of the four-step setup wizard.*

## The workflow

Everything for a book happens on its project Dashboard, which has four stages: Transcribe, Generate prompts, Character descriptions and Render images. Each tab also has a short guide that opens the first time you visit it and can be reopened from the Guide button; the steps below are the short version.

**Create a project.** From the project chooser, click **Add Project** and choose one of three import types:

- **Audiobook Folder:** one audiobook per subfolder. Subfolders become volumes and cover art is discovered automatically.
- **EPUB Novels:** a folder containing EPUB files.
- **Text Transcripts:** one or more `.txt` files, divided into chapters at `==CHAPTER==` markers.

<p align="center">
  <img src="docs/screenshots/import.png" alt="The Import New Project dialog on the Audiobook Folder tab, with four detected volumes, each showing a cover found badge" width="600">
</p>

*Importing an audiobook folder: subfolders are found as volumes, with cover art matched automatically.*

**1. Transcribe.** For audiobooks, pick the speech-to-text engine and device in Settings, then start transcription from the Dashboard. Progress is shown in the browser tab title. When it finishes, review the transcript in the book workspace. Audiobook transcripts usually need no editing and can be approved together with **Approve All** on the Dashboard. For EPUB and text imports, use the transcript editor to remove front matter and check the chapter divisions, then save and approve. If an audiobook transcript has spelling or punctuation errors, the **Source Text** tab can replace it with text from the matching EPUB while keeping the word timings.

**2. Generate prompts.** Set the chunk size (words per shot) under **Options**, then run **Generate Prompts**. The shot planner assigns a shot type to each passage and the LLM writes the target quote and the style-ready visual prompt for every shot. A live feed shows quotes and prompts as they are produced. The prompt templates themselves can be edited and tested in the Prompt-Gen Playground before a run.

**3. Character descriptions.** Once prompts exist, the bracketed character tags are collected automatically. The **Characters** tab is where the cast is cleaned up (duplicates and misspellings merged, nicknames attached as aliases) and where visual profiles are filled, either one character at a time or in bulk with **Fill Descriptions**. This step is recommended but not required: characters without a description still render, using a placeholder look.

**4. Render images.** Pick a style set and workflow under **Style & Workflows**, then choose the style and start rendering from the Dashboard. The sidebar shows rendering speed and an estimated time remaining, with completed images listed below. **Free VRAM** in the top bar asks ComfyUI and the LLM host to release their loaded models and cache, which is worth doing after prompt generation. Character descriptions are resolved at render time, so after editing a profile, rerender the affected shots to see the change.

<p align="center">
  <img src="docs/screenshots/dashboard.png" alt="A project Dashboard showing the four numbered stages and the volumes table beneath them" width="860">
</p>

*A project Dashboard: the four stages at the top, with the books sidebar and the volumes table below.*

**Review and fix shots.** Open a book from the sidebar to get its workspace: a grid of every shot with its render, quote and character tags. Clicking a card opens the review viewer, where you can approve or delete the image, change the shot type, ask for a **New Prompt**, check the surrounding narrative text, or edit the prompt directly. Approving is a tracking mark for your own review; rendering resumes by skipping images that already exist, so **Regen** only fills in missing or deleted shots.

**Package and play.** The **OIS Packager** tab builds the finished pack once images are rendered. Set the shared metadata, image size and WebP quality, cover art injection and chapter-bound timing, then check the per-volume status grid; volumes with no rendered images are blocked. Per-book metadata and extra variants (Desktop landscape, Static with no animation) can be configured before clicking **Build Illumination Packs**, which writes a `.zip` beside each audiobook. The pack is in the [Open Illuminations Standard](https://github.com/neshani/open-illuminations-standard) format and opens directly in the Audiobooks Illuminated player for [desktop](https://audiobooksilluminated.com) or [Android](https://play.google.com/store/apps/details?id=com.audiobooksilluminated).

<p align="center">
  <img src="docs/screenshots/player.png" alt="The Audiobooks Illuminated desktop player showing an illustration of two people inside a hut, with the book title, chapter, narration subtitles and playback controls over it" width="760">
</p>

*The desktop player with a packaged book open.*

<p align="center">
  <img src="docs/screenshots/packager.png" alt="The OIS Packager showing global metadata fields, asset downscaling options and a project volumes telemetry panel with a book's metadata overrides" width="620">
</p>

*The OIS Packager: shared metadata and asset options at the top, per-volume status and overrides below.*

## Bring your own workflow

The starter workflows are examples. Any ComfyUI workflow exported as API JSON can be used instead:

1. Open your workflow in ComfyUI.
2. In the positive prompt node, replace the prompt text with exactly `<prompt>`. In the negative prompt node, use `<negprompt>`.
3. In ComfyUI settings, enable **Developer Mode**, then choose **File → Export (API)**.
4. Save the `.json` file into the `./workflows/` folder in ABI-Pipeline.

<p align="center">
  <img src="docs/screenshots/comfyExport.png" alt="ComfyUI's File menu with Export (API) highlighted in two numbered steps" width="420">
</p>

The workflow appears in the picker under **Style & Workflows**. Values found in its nodes (image size, sampler settings, checkpoint, LoRAs) become editable overrides per style or shot type without touching the JSON. The disk buttons in that panel save a value back to the workflow file if you want to make an override the new default.

## Additional Features

A few supporting tools in the app are worth knowing about, even though none are required for a full run.

- **GPU monitor and Free VRAM.** With an NVIDIA GPU, the top bar shows live utilisation, VRAM use, temperature and power draw (hover it for the full readout), and the **Free VRAM** button asks ComfyUI and the LLM host to unload their models and cache. When their paths are configured, the top bar also offers launch buttons for ComfyUI, the LLM host and ABI-Subtitles.

  <img src="docs/screenshots/gpu-monitor.png" alt="The GPU telemetry popover showing core load, VRAM allocated, temperature and power draw for an NVIDIA GeForce RTX 3090" width="340">

  *The GPU telemetry readout in the top bar.*

- **Character lookup and Find Clothing.** For one character, **Find Description** searches the web, a wiki, the book text, or makes a best guess from what is known; the bulk **Fill Descriptions** dialog can also use a reference file. Findings collect in a list to tick and apply; nothing is written until you confirm. **Find Clothing** reads the scene text around a chosen shot, offers the outfits it finds, and saves the ones you tick as an attire change point on the timeline.
- **Narrative Context and prompt edits.** In the review viewer, the **Narrative Context** panel expands to show the transcript around the shot, with buttons to load 1,000 characters before or after, so a prompt can be checked against the passage it came from. The workspace's prompt editor edits quotes and visual prompts beside the image, with find and replace across the book.
- **LoRA contact sheets and the Visual LoRA Chooser.** From the tools menu, give the contact sheet tool a list of LoRA files with trigger words and strengths (`path | trigger words | strength`). It renders a set of benchmark prompts with each LoRA on a chosen workflow and stitches the results into labelled contact sheets. Benchmarked LoRAs then appear in the Visual LoRA Chooser with preview thumbnails, trigger words and strengths, so a LoRA can be picked without remembering its settings, and its trigger words added to the prompt prefix.

  <img src="docs/screenshots/lora-chooser.png" alt="The Visual LoRA Chooser listing benchmarked LoRA files beside a preview grid of sample renders and its trigger words" width="560">

  *The Visual LoRA Chooser: pick a benchmarked LoRA to preview its renders and reuse its trigger words and strength.*

- **Workflow overrides and style sets.** A style set is the shared look for a book: a prompt prefix, suffix and negative prompt for Character shots, plus optional overrides for Wide, Insert and Single shots. It is bound to a ComfyUI workflow and can override values discovered in that workflow (size, sampler, checkpoint, LoRAs) without editing the JSON.

  <img src="docs/screenshots/workflow-overrides.png" alt="The Engine and Workflow Settings panel showing auto-discovered workflow overrides for the Wide shot type, including a resolution selector and a LoRA node with file and strength" width="480">

  *Editing the Wide shot type's overrides for a style set, with the workflow's own nodes detected automatically.*

- **Help from another AI.** Both playgrounds have an AI Toolkit. It copies a ready-made brief (style rules, sample prompts and quotes, or a labelled contact sheet of test renders) to paste into ChatGPT, Claude or another chat model for feedback on style wording, prompt templates or variants. The Prompt-Gen Playground also runs A/B tests of two prompt-template variants on the same passages.
- **Transcript repair.** The **Source Text** tab can match a folder of EPUBs to volumes by title and replace ASR transcripts with the book's own text, rebuilding word timings as it goes. The previous transcript is backed up and can be reverted.
- **Project tools.** The tools menu also holds Duplicate project, Scan output folder, Rerun setup wizard, and a cleanup for ComfyUI output files created by the pipeline.

## Feedback and support

ABI-Pipeline is a personal project shared as is. If something breaks or does not make sense, open an issue at https://github.com/neshani/ABI-Pipeline/issues. Include what you were doing and any error lines from the console window, since server-side errors are printed there and not in the browser.

## License

ABI-Pipeline is released under the Apache 2.0 License. See [LICENSE](LICENSE).
