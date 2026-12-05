"""Prompts of the audit agents. Changing any text here changes PROMPT_HASH, which is stored with every result."""
import hashlib
import json

BACKGROUND = """BACKGROUND
A video world model reads a clip as one long sequence of tokens. A clip is a list of elements, in order, for example "rgb0,d0,c01,f01,d1,rgb1,t0":
- rgbN is an RGB frame. dN is a depth map of frame N. fAB is optical flow (motion) from frame A to frame B. cAB is the camera motion between frames A and B (8 numbers). t, tQn, tAns are text (caption, question, answer).
- A frame is cut into 16x16-pixel patches. Only a random subset of a frame's patches is in the sequence, in random order. Each patch is written as one POINTER token (it gives the patch location, before its content) followed by its CONTENT tokens (RGB 4, depth 2, flow 2).
- The model reads left to right. At a token it knows only the tokens up to and including that token.
We study one internal "feature" of this model: a number computed at every token. It is zero at most tokens and positive ("fires") at a few. Every example marks ONE token.

HOW TO READ AN EXAMPLE PICTURE
- Main panel: the element that holds the marked token, with the token's patch boxed. MAGENTA box: the marked token is a content token of that patch (the model has read this patch, at least partly). YELLOW box: the marked token is the patch's pointer token (the model knows the patch location but has NOT read its content yet; it is about to predict it).
- Darkened patches come later in the sequence: the model has not seen them at the marked token. Flat grey means the patch is not in the sequence at all.
- Depth maps: bright = near, dark = far (relative within the frame). Flow maps: colour = direction of motion, stronger colour = faster, near-white = no motion.
- "zoom" panel: the area around the boxed patch, enlarged.
- Bottom row: up to three earlier elements of the same clip (the model has already read them), with a WHITE box at the same patch location.
- Text and camera tokens have no patch: the picture shows the text read so far with the marked token in [[ ]], and earlier elements.
Each example also has a metadata record: element, token kind, patch position, what the model has to predict next, earlier text.
"""

SCHEMA = """{
 "description": "<= 80 words: the rule for when the feature fires at the marked token",
 "fires_on": "<= 40 words",
 "does_not_fire_on": "<= 40 words: close cases where it stays at zero",
 "modalities": ["subset of: rgb, depth, flow, campose, text"],
 "token_kinds": ["subset of: pointer, content"],
 "localized": true or false,
 "geometry_claim": "one of: none, near, far, depth_edge, moving, static, motion_direction, camera_motion",
 "geometry_detail": "<= 25 words, or empty",
 "ablation_prediction": {"most_affected_prediction": "one of: rgb, depth, flow, campose, text, pointer, none", "effect": "<= 30 words"},
 "confidence": 0.0 to 1.0
}"""

PROPOSER = BACKGROUND + """
TASK
Your folder holds card.json and the pictures it lists (ex_01.png, ex_02.png, ...): tokens from held-out clips for ONE feature.
card.json gives, for every example, its metadata and the feature's ACTIVATION at the marked token relative to the feature's largest activation (1.0 = strongest, 0 = does not fire). Groups: "top" (strongest), "middle", "weak" (barely fires), "inactive" (0; picked to look similar to firing examples). Firing examples have an extra heat panel: red shows where else in the same element the feature fires.
Read card.json first, then look at ALL pictures (you may Read several in one step).

Write ONE description of when this feature fires, such that a person who sees only a new picture and its metadata (no activation, no heat panel) can decide whether the feature fires at the marked token.
- It must be falsifiable: say what makes it fire and name close cases where it does NOT fire.
- Say which modalities and token kinds it fires on when that matters (for example: only depth content tokens; RGB and depth at the same place; pointer tokens only).
- Prefer the simplest rule that separates firing examples (including the weak ones) from inactive ones. If the cause is visible image content, describe it. If the only regularity is the token's type or position, say so plainly. Do not add a story the examples do not support.
- "localized" is true if, inside one frame, the feature fires on particular patches rather than on nearly all patches of that element.
- Also predict the effect of switching this feature off inside the model: which kind of next-token prediction would get worse most.

Finish with one JSON object in a ```json block, with exactly these keys:
""" + SCHEMA

TESTER_1 = BACKGROUND + """
TASK (round 1 of 2)
Two analysts each wrote a description of the SAME feature from the same examples. You test them on new clips: find which description predicts the feature better, and where each one fails.

DESCRIPTION A:
{desc_a}

DESCRIPTION B:
{desc_b}

Statistics of this feature computed by code on other clips (not written by the analysts):
{stats}

Your folder holds round1.json and {n} new pictures (r1_01.png, ...). Whether the feature fires on them is hidden. Some fire and some do not. They include weak firings, tokens where a closely related feature fires but this one does not, and non-firing tokens from clips where this feature fires elsewhere.
Read round1.json and look at all pictures. For each example decide what description A predicts (fires or not) and what description B predicts. Apply each description literally, as written.

Then choose the attack for round 2, the kind of example most likely to expose a weakness in these descriptions:
- "weak": barely-firing tokens mixed with similar non-firing tokens
- "neighbors": tokens where a closely related feature fires, mixed with true firings
- "same_clip": non-firing tokens in the same elements where the feature fires elsewhere, mixed with firings
- "other_modality": the token at the same patch location in a different modality (RGB vs depth vs flow) of the same clip, mixed with firings
- "random": firings mixed with random tokens of any modality and token kind

Finish with one JSON object in a ```json block:
{{"predictions": [{{"id": "r1_01", "A": true, "B": false}}, ...all examples...], "next_attack": "...", "why": "<= 40 words"}}
"""

TESTER_2 = """ROUND 1 RESULT (computed by code)
{result}

TASK (round 2 of 2)
Your folder now also holds round2.json and {n} new pictures (r2_01.png, ...), drawn with the attack "{attack}". Whether the feature fires is hidden again.
Look at all of them and predict, for each, what description A says and what description B says, applying each literally.

Finish with one JSON object in a ```json block:
{{"predictions": [{{"id": "r2_01", "A": true, "B": false}}, ...all examples...]}}
"""

TESTER_3 = """ROUND 2 RESULT (computed by code)
{result}

FINAL TASK
Choose the description that predicted the feature better over both rounds. You may revise it ONCE to fix failures you saw in the two rounds. A revision must stay a single falsifiable rule, must not add claims the evidence does not support, and should stay simple. If neither description predicts the feature better than guessing, still give the better one and say so in "tester_notes".
The result will be frozen and then scored by someone else on new clips.

Finish with one JSON object in a ```json block with exactly these keys:
{{"chosen": "A or B", "revised": true or false, "tester_notes": "<= 60 words: what failed, what was changed",
""" + SCHEMA[1:].replace("{", "{{").replace("}", "}}")

SCORER = BACKGROUND + """
TASK
Below is a description of one feature. Your folder holds questions.json and {n} pictures (q_01.png, ...). For every example decide whether the feature fires at the marked token, using only the description, the picture and the metadata.
About half of the examples fire. Some non-firing examples were chosen to be hard (similar looking). Apply the description as written; do not guess a different rule.

DESCRIPTION OF THE FEATURE:
{description}

Read questions.json and look at ALL pictures (you may Read several in one step).
Finish with one JSON object in a ```json block:
{{"answers": [{{"id": "q_01", "fires": true, "p": 0.9}}, ...all {n} examples...]}}
where "p" is your probability (0 to 1) that the feature fires.
"""

NO_DESCRIPTION = "(No description is available for this feature. Make your best guess from the pictures alone.)"

ALL = dict(background=BACKGROUND, schema=SCHEMA, proposer=PROPOSER, tester_1=TESTER_1, tester_2=TESTER_2, tester_3=TESTER_3,
           scorer=SCORER, no_description=NO_DESCRIPTION)
PROMPT_HASH = hashlib.sha256(json.dumps(ALL, sort_keys=True).encode()).hexdigest()


def describe(d):
    """Text of a description as shown to the tester / scorer (the ablation prediction and confidence are not shown)."""
    keys = ["description", "fires_on", "does_not_fire_on", "modalities", "token_kinds", "localized", "geometry_claim", "geometry_detail"]
    return "\n".join(f"{k}: {json.dumps(d.get(k)) if not isinstance(d.get(k), str) else d.get(k)}" for k in keys if d.get(k) not in (None, ""))
