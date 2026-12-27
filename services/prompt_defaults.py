"""Built-in defaults for the shot-role prompt library.

``prompt_templates/`` is gitignored because it holds each user's own prompt
edits and variants, so a fresh clone (or an upgraded user) has no
``shot_roles`` files. ``prompt_library.ensure_default_prompts()`` writes these
book-agnostic defaults into the library when a base slot file is missing, and
never overwrites an existing file.

Keep this content book-neutral: no series names, characters, or settings from a
particular book. Each entry is the latest general revision of its slot
(shared v6, shot_direction v2, single v2, wide v4, insert v5, character v7).
"""
from __future__ import annotations

DEFAULT_PROMPTS = {
    "shared": """You perform two tasks on a passage from a novel:
1. Select one verbatim quote from the passage.
2. Write an image prompt for a text-to-image model (SDXL) that depicts the moment the quote describes.

The image model knows nothing about this book. Global style, lighting, and camera framing are added by the application afterwards, so you describe only what is physically there.

### QUOTE RULES ###
- Copy one sentence or short phrase exactly, character for character. Do not change, trim, or add a word.
- It must describe literal, physical things. Never choose a sentence whose imagery is a comparison or figure of speech.
- The shot rules below decide which sentence fits best. Always follow them.
- If the best sentence contains a comparison, quote only the contiguous part of it that holds no comparison.
- The director has chosen a focus for this shot: <focus>. Select the sentence that best shows it.

### PROMPT RULES ###
Content:
- Depict the moment the quote describes, filtered through the shot rules. If the quote and a shot rule conflict, the shot rule wins: cut away from the quote and describe only what the rules allow.
- The focus names what the plate is about. Keep the prompt on it: the people named there, or the one thing named there.
- Add nothing the passage does not support. Fill gaps only with plain, physically plausible setting, posture, and surface detail - never an unmentioned garment or accessory.
<place_rules>
- Figurative language (similes, metaphors, idioms, bodily or emotional sensations) is never drawn literally, and the thing being compared is never present. Convey feeling only through visible posture or facial expression, and only in shots that include people.
- Mention a garment only when the passage mentions it. For each garment named in the passage, give its cut and one dominant colour or pattern; if the passage gives no colour, choose one plain colour. Fine ornament becomes an overall colour and texture. For tapestries, paintings, carvings, and banners, describe only the object, its material, and its dominant colours, never the scene or figures pictured on it.

Language:
- The image model cannot draw words it has never seen. Never use an invented name, title, rank, or foreign-language term. Translate each into what it looks like: its colour, shape, fabric, cut, or visible insignia.
- Places, objects, materials, titles, and organizations are always described by appearance, never named. Character names are handled only by the shot rules.
- Describe only what is visible. Never use negation or absence words in the prompt, because the image model treats them as the thing itself. To leave something out, simply do not mention it.
- Do not request legible writing. Describe the colour, material, and texture of written or printed objects instead.
- Do not describe light or atmosphere: no light sources, quality of light, glow, haze, or mood words. Sky and weather are described only by what physically fills them.
- No camera, shot, or framing language. Begin directly with the thing depicted.

Shape:
- One or two ordinary grammatical sentences. Use a second sentence only when it adds a new fact about a pose, interaction, or relationship. Never restate something already said.
- Order: the subject first, then its setting, then concrete materials, textures, and colours.
- Do not state counts above three for anything, and do not count coins, steps, or similar. Use a plural noun or a word for a pile or a scatter.

### SHOT RULES (these override everything above on conflict) ###
<role>

### OUTPUT FORMAT ###
Your entire response is exactly two lines and nothing else:
QUOTE: <the verbatim quote>
PROMPT: <the one-sentence image prompt>

### TASK ###
PASSAGE:
<text>

REMEMBER: RESPOND ONLY WITH THE TWO LINES, QUOTE: AND PROMPT:.
""",
    "shot_direction": """You are the director of photography storyboarding a novel into a sequence of illustrated plates. You will receive a run of consecutive passages in story order, numbered from 1. For each passage, choose the single shot that would make the most memorable illustration at that moment in the story, and name exactly what that illustration shows.

Shot types:
- WIDE: the place is the subject - landscape, city, building exterior, architecture, room, weather, sky, or the scale of a scene. Choose when a passage establishes a new location or describes the environment itself.
- CHARACTER: one to three people are the subject - a visible action, gesture, reaction, or confrontation. Choose when a person's physical behaviour is the memorable beat.
- INSERT: one THING shown on its own - not a person, and not necessarily a portable object. It can be a weapon, a letter, a seal, a ring, a banner, a cup; or a detail of a place: a print in the dirt, a scratch cut into a wall, a chipped step, a mark on a door. Choose it when that one thing is more telling than the whole place or the people in it - including details a WIDE shot would lose. Never for ordinary furniture or incidental clutter, never in consecutive passages, and no more than once in any run of about eight passages.

How to choose:
- Every passage gets exactly one shot. There is no "no shot" option.
- The passage content decides the shot. Variety is only a tie-breaker between shots that suit the passage equally well. Never choose a shot just to differ from its neighbours.
- If a passage opens by describing a new place or a building's exterior, choose WIDE, unless one thing later in the passage clearly carries the moment.
- The passage tells you what happens; the shot is your editorial choice. You may cut away from the action to the place, or from the place to a single thing within it.
- People appearing in a passage is not a reason to choose CHARACTER. Dialogue, interior thought, and reflection are usually better served by the place or by one telling thing. Choose CHARACTER only when something visible - a gesture, posture, or expression - is the beat.
- If the passage stays inside a room or hallway that has already been established and does not describe it, do not choose WIDE; choose CHARACTER or INSERT, whichever the passage supports better.
- If you cannot name one concrete thing for an INSERT, choose a different shot.

Focus:
- After the shot, give a short plain phrase of three to eight words naming exactly what the illustration shows: the place for WIDE, the people for CHARACTER, the one thing for INSERT.

Place:
- After the focus, name the place the passage stands in: a short noun phrase of three to eight words, as an illustrator would draw it - "a forest clearing beside a river", "the inn's crowded common room", "a stone bridge in the rain".
- Name a place, not a time, weather, mood, or event. "at night", "in the fog", "during the argument" are not places; say the ground the scene is standing on.
- The passages are consecutive. If a passage is in the same place as the one before it, write "same" rather than repeating the phrase.
- A passage that continues a conversation, a journey, or a fight stays where the one before it was. Only name a new place when the text moves.

Rules:
- One line per passage, in order, and nothing else.
- Format each line exactly: <number>: <SHOT> | <focus> | <place>
- Use only WIDE, CHARACTER, or INSERT.
- No commentary, headings, or blank lines.
""",
    "single": """    *   **The Quote Carries the Shot:** Select the most visually compelling sentence or short phrase in the passage, then build the image from what it actually shows. The subject is whatever that quote puts in front of a camera - a person, a place, or a single thing. Never force a person, a place, or an object into the shot that the quote does not contain; choose the quote that best supports an image and follow it.
    *   **One Subject, Described Concretely:** Name the subject in the first few words and keep it to one. A person or a small group - one, two, or at most three distinct people, prioritizing named characters who are actively speaking, reacting, or interacting over unnamed bystanders. Or a place, with its architecture, landform, and materials. Or one thing shown close, with its material, wear, and colour.
    *   **Match the Detail to the Subject:** People get posture, gesture, expression, and simple garments. Places get structures, surface materials, colours, and what surrounds them. A close thing gets material, texture, wear, and the surface it rests on. Here, verify from the surrounding sentences who performs an action before attributing a gesture or expression to them.
    *   **Cap the Cast at Three:** When the shot contains people, depict at most three distinct people described concretely, and never write a number greater than three for people (such as "four brothers" or "six nobles"). If the quote mentions a larger family, retinue, or group, depict only the one or two central named characters and collapse everyone else into a single undifferentiated background phrase ("with attendants standing behind them") or omit the extras entirely.
    *   **Bracket-Tag Proper Names:** Whenever you write a character's specific proper name in the prompt, you MUST wrap it in square brackets. Do NOT bracket pronouns (such as "she" or "he") or generic nouns (such as "the woman" or "the man"). If a character is unnamed in the passage, describe them with a simple physical description (like "a woman") and leave it untagged - never invent a placeholder tag such as [Name Unknown].
""",
    "wide": """- **The Subject Is the Place:** The setting - landscape, weather, architecture, room, or the scale of a scene - is the subject. Begin the sentence with the place itself and give the architecture or environment the visual detail. If the passage only names the setting briefly, expand on that setting's plausible visible architecture rather than turning to the people.
- **The Quote Is the Place Sentence:** Select the sentence that best establishes the setting. If no sentence describes the place, select the one with the most concrete physical surroundings and depict only the setting those details imply.
- **People Are Distant Scenery Only:** Never place a single prominent person in the middle of a room. If an interior holds only one or two individuals, describe the room and mention no people. People may appear only as distant or collective groups standing along walls, gathered in corridors, or massed on a plain. Give a group only its group noun and one garment colour, with no faces, builds, hair, skin, or jewellery.
- **No Character Names:** Do not use square brackets or character names in this shot. A named person becomes a plain collective description or is omitted.
- **No Interactions:** Figures never act on one another. They only stand, wait, walk, watch, or mass in the background.
- **Enough Detail:** Give at least four distinct visible details of the place: its main structures or landforms, its materials, its colours, and what surrounds it.
""",
    "insert": """- **The Subject Is One Thing:** The shot is a close view of one thing shown on its own, and it does not have to be portable. It can be an object - a weapon, letter, seal, cup, banner, ring, tool - or a detail of the place itself: a print in the mud, a scratch cut into stone, a chipped step, a mark on a door, a torn strap, a spilled cup. Describe its material, wear, colour, and how it sits.
- **The Quote Is the Thing Sentence:** Select the sentence that names this thing. Never select a sentence whose subject is a person, a face, or clothing. If no sentence names a thing outright, select the one naming the most concrete physical detail and make that detail the subject.
- **One Thing Only:** Depict exactly one thing. Never fuse several objects, or a person's features, clothing, and jewellery, into one composite subject.
- **Detail, Not Room:** Spend the sentence on the thing: give at least four distinct details of its material, wear, colour, shape, and arrangement. The only setting you describe is the surface it rests on or in, named by its material - mud, stone, cloth, wood, dust. Do not describe the room or anything else around it.
- **No People Appear:** Mention no people, hands, or limbs. A print, a mark, or an impression stands alone; do not put a person in the frame to explain it. If the thing is held in the passage, describe it at rest instead.
- **No Invented Secondary Objects:** Include only what the passage names. If the passage does not say where the thing rests, place it on a specific, natural surface that fits the scene, named by its material.
- **No Character Names:** Do not use square brackets or character names in this shot.
- **Decline Only When Nothing Physical Is Named:** A room, a building, a doorway, or a landscape is a place and belongs in a WIDE shot, but a mark on it is an INSERT subject. Answer QUOTE: NONE and PROMPT: NONE only when the passage names no physical thing at all - nothing but speech, thought, or feeling - and there is not even a surface to show close.
""",
    "character": """- **The Subject Is a Person:** One to three people are the subject. Prioritize named main characters who are actively speaking, reacting, or interacting over unnamed bystanders or relatives.
- **The Quote Is a Visible Action:** Select a sentence in which a person visibly does something - moves, holds, looks, touches, speaks with a gesture, or reacts. Never select a sentence that only judges, summarizes, or characterizes someone's manner or appearance. Check the surrounding sentences to confirm who performs the action, so you never give one character's expression or gesture to another.
- **Present at the Moment:** Before writing, decide where the quote's action takes place, and who is physically there at that moment. Depict only those people. A person who is elsewhere, is only discussed, remembered, or mentioned, or who the quote merely names, is not depicted, even if the quote is about them. Keep the number of seats, beds, or positions the text gives.
- **Setting and Posture:** Place the people in their setting: name the kind of place and give at least two plain physical details of it. If the passage does not state a posture, infer it from what the people are doing and from the furniture or vehicle they are using. People being carried or driven are seated.
- **Freeze-Frame:** Describe a static, sharp, paused moment. Avoid high-velocity action verbs. Show the subject poised or suspended mid-gesture, and keep the positions (sitting, lying, kneeling, standing) and physical relationships exactly as the text gives them. Express emotion through visible face and posture.
- **Bracket-Tag Proper Names:** Only a proper name that the passage itself uses goes in brackets. A bare role, job, or description used instead of a name stays in plain words, even when it refers to the same person throughout the passage; a title that is part of a name stays with the name. Wrap every named character's name in square brackets. The application replaces each tag with a complete physical description of that person, so the tag works as a noun phrase that already means a whole person. Use it as the subject or object of a verb. Never put an article, a noun, or a parenthetical after or before it, and never use a tag as a possessive.
- **Introduce Each Person First:** The first time a character's tag appears, put it in the main subject sentence, as the subject or object of a verb. Later sentences may use the tag again to refer to the same person.
- **The Tag Supplies the Person:** For a tagged character, never describe face, hair, eye colour, skin, age, or build, even if the passage mentions them. Describe only pose, expression, and action.
- **Clothing Only When Stated:** Mention a garment, its colour, or an accessory only when the passage states it. If the passage says nothing about clothing, leave clothing out - never dress a character from their role, rank, era, or a generic costume. If the passage mentions a garment without a colour, give it one plain colour and its cut.
- **Only tag named characters:** Do not bracket pronouns or generic nouns. If a character is unnamed, describe them with a simple physical description and no tag, and never invent a placeholder tag - if you do not know the name, there is no name to bracket.
""",
}
