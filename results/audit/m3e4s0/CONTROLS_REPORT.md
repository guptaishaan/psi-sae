# Controls report

Audit tag: m3e4s0. Thresholds: {"planted_bal_acc": 0.75, "nodesc_lo": 0.4, "nodesc_hi": 0.6, "wrong_label_max": 0.6}

## Verdicts

- **1 planted features**: FAIL
- **2 no-description baseline**: NOT RUN
- **3 wrong label**: NOT RUN
- **4 split leakage and blinding**: PASS

## 1. Planted features (known rule)

| id | rule | expected | status | det. bal. acc. [95% CI] | localisation | description written by the agents |
|---|---|---|---|---|---|---|
| P1 | dark_rgb: RGB content tokens (not pointers) of very dark patches (mean luminance <= 0.05); | validated | validated OK | 0.97 [0.94, 1.00] | 0.88 | Fires on RGB content tokens (any of the 4 codes, from the first) of a patch that is predominantly near-black: unlit background, deep shadow, black object. Faint colour tint (green, blue, purple) or a small lighter band or streak within the patch does not prevent firing. Roughly binary; cleanest black patches strongest. Position, frame index, task, depth and motion do not matter. |
| P2 | near_depth: depth content tokens of the nearest patches (normalised disparity >= 0.80, bri | validated | validated OK | 0.94 [0.88, 0.99] | 0.95 | Fires on depth content tokens (code 1 or 2) of a flat patch whose depth is very light to near-white, i.e. within the near/foreground region of the frame. It need not be the single brightest patch: light patches a little dimmer than the nearest ones still fire. Near on/off (about 0.8-1.0). Most firings are on foreground ground, floor or table in the lower frame or on close objects. |
| P2_opus |  |  | validated MISMATCH | 0.95 [0.90, 0.99] | 0.95 | Fires on depth-map content tokens (either code) whose patch is saturated near-white, i.e. at the frame's nearest depth, like the frame's whitest patches. It fires whether the patch is isolated or in a bright cluster, anywhere in the frame, though usually it is foreground ground at the bottom. Light-grey patches even slightly below the frame's maximum brightness do not fire. |
| P3 | fast_flow: flow content tokens of the fastest-moving patches (coarse motion magnitude >= 1 | validated | validated OK | 0.88 [0.80, 0.95] | 1.00 | Fires on optical-flow content tokens (either code) of a patch whose flow magnitude is very large: the patch colour is fully saturated with no white mixed in. Hue/direction matters little: pure red, orange, hot pink, magenta, violet, azure, cyan, turquoise, pure green and lime all fire at similar strength. Silent when the colour is even moderately lightened (medium speed), and on pale or white patches. |
| P3_opus |  |  | validated MISMATCH | 0.88 [0.80, 0.94] | 1.00 | Fires on optical-flow content tokens (code 1 or 2) whose patch shows vivid, fully saturated flow colour, meaning large motion, in almost any direction: red, orange, lime, green, cyan, azure, blue, violet, hot pink. It stays at zero on pale, pastel or near-white patches, and also on lighter, whitish-tinted colours even when fairly strong (periwinkle, light lime, orchid). Within a flow map it lights up only the fastest patches. Never fires on other modalities or on pointer tokens. |
| P4 | linked_bright: RGB content tokens of very bright patches (luminance >= 0.92), and depth co | validated | validated OK | 0.96 [0.93, 1.00] | 0.97 | Fires on content tokens of patches that are flat, featureless and very bright white or near-white: overexposed sky/window, snow, white paper/wall/background, including bright cream/ivory and very pale cool white (somewhat weaker). On RGB it fires on the white patch itself, at any content code position; on depth it fires at patches whose already-seen RGB location is bright white, whether depth is far or near. Roughly binary, strongest on pure white. |
| P4_opus |  |  | validated MISMATCH | 0.96 [0.91, 1.00] | 1.00 | Fires on content tokens of patches whose RGB appearance is near-white / washed-out bright (white walls, paper, overexposed sky, snow, bright cream or faintly tinted white surfaces). Mainly RGB content tokens of such patches (any code index); also depth content tokens at locations where the earlier RGB frame was near-white, whatever the depth value. Near-binary: white patch -> on, otherwise zero. |
| P5 | left_edge_ptr: pointer tokens of RGB patches in the two left-most patch columns (x <= 1) | validated + flagged by position check | validated OK | 1.00 [1.00, 1.00] | 1.00 | Position feature: fires on RGB pointer tokens whose patch lies in the leftmost columns of the frame (patch_x = 0 or 1), at any row, any frame index, any grid size, regardless of image content or how many patches were already read. Activation is near-saturated (about 0.83-1.0) whenever it fires. |
| P6 | noise: a random 0.4% of RGB content tokens, no rule | not_validated | not_validated OK | 0.47 [0.38, 0.59] | 0.50 | Fires only on RGB content tokens (any of the 4 codes), on a sparse scattering of isolated patches per frame. No visible property predicts which: firing patches are dark, pale, grey, coloured, flat or textured, and inactive ones look alike. Probably tied to specific RGB codebook values just read, not to scene content, position, frame index or task. Base rate within RGB content is low (median 9 tokens per clip). |
| P6_opus |  |  | not_validated OK | 0.47 [0.39, 0.56] | 0.45 | Fires only on RGB content tokens (any of the 4 codes, any frame or task), at a sparse, seemingly random subset of patches, a handful per frame. No visible image property (brightness, colour, texture, edges, depth, motion, position) separates firing from silent patches; it likely depends on the specific code values. In practice, the most a viewer can say is: RGB content token means it might fire; anything else means it does not. |
| P7 | colour_word: text tokens that are a colour word (red, blue, green, white, black, yellow, b | validated | validated OK | 0.94 [0.89, 0.99] | 1.00 | Fires on a text token that is itself a basic colour word (black, white, red, blue, green, brown, gray, yellow, purple; any capitalisation, with or without leading space), in captions, questions, answers or instructions. Activation is all-or-nothing: full strength on the colour word, zero elsewhere. It depends on the word, not the image, and fires even when no image precedes the text. |

## 2. No-description baseline and shortcut rules

| feature | with description | no description | best shortcut rule | shortcut bal. acc. | description beats shortcut by |
|---|---|---|---|---|---|
| 10073 | 0.76 | - | family | 0.64 | +0.12 |
| 10204 | 0.66 | - | family | 0.61 | +0.05 |
| 11019 | 0.65 | - | family | 0.60 | +0.05 |
| 11342 | 0.59 | - | family | 0.74 | -0.15 |
| 1135 | 0.71 | - | family | 0.69 | +0.03 |
| 12180 | 0.70 | - | family | 0.71 | -0.01 |
| 13203 | 0.72 | - | family | 0.62 | +0.10 |
| 1377 | 0.76 | - | family | 0.68 | +0.09 |
| 14146 | 0.64 | - | type | 0.50 | +0.14 |
| 14184 | 0.70 | - | family | 0.79 | -0.09 |
| 14637 | 0.69 | - | family | 0.74 | -0.05 |
| 1467 | 0.47 | - | type | 0.53 | -0.05 |
| 1525 | 0.82 | - | family | 0.65 | +0.17 |
| 1538 | 0.69 | - | family | 0.73 | -0.04 |
| 15512 | 0.70 | - | family | 0.66 | +0.04 |
| 1768 | 0.64 | - | family | 0.68 | -0.04 |
| 1790 | 0.68 | - | family | 0.64 | +0.04 |
| 2013 | 0.65 | - | kind | 0.51 | +0.14 |
| 2241 | 0.74 | - | family | 0.61 | +0.12 |
| 23081 | 0.82 | - | family | 0.65 | +0.17 |
| 2372 | 0.72 | - | family | 0.69 | +0.04 |
| 2570 | 0.57 | - | family | 0.64 | -0.06 |
| 2798 | 0.60 | - | family | 0.56 | +0.04 |
| 28480 | 0.75 | - | family | 0.78 | -0.03 |
| 2919 | 0.64 | - | family | 0.64 | +0.00 |
| 29576 | 0.72 | - | family | 0.73 | -0.00 |
| 2959 | 0.74 | - | family | 0.78 | -0.04 |
| 3090 | 0.64 | - | family | 0.65 | -0.01 |
| 30997 | 0.56 | - | type | 0.51 | +0.05 |
| 3319 | 0.66 | - | family | 0.62 | +0.04 |
| 365 | 0.93 | - | type | 0.51 | +0.41 |
| 3823 | 0.75 | - | type | 0.55 | +0.20 |
| 3905 | 0.64 | - | family | 0.74 | -0.10 |
| 393 | 0.49 | - | type | 0.53 | -0.04 |
| 4018 | 0.69 | - | element | 0.72 | -0.04 |
| 42379 | 0.54 | - | type | 0.50 | +0.04 |
| 4367 | 0.54 | - | family | 0.73 | -0.19 |
| 4531 | 0.66 | - | family | 0.70 | -0.04 |
| 4746 | 0.69 | - | family | 0.65 | +0.04 |
| 4923 | 0.56 | - | type | 0.51 | +0.05 |
| 5010 | 0.66 | - | family | 0.79 | -0.12 |
| 5018 | 0.66 | - | type | 0.56 | +0.10 |
| 51083 | 0.56 | - | modality | 0.53 | +0.04 |
| 5129 | 0.81 | - | family | 0.75 | +0.06 |
| 51796 | 0.60 | - | modality | 0.58 | +0.03 |
| 5199 | 0.61 | - | family | 0.71 | -0.10 |
| 5424 | 0.64 | - | family | 0.73 | -0.09 |
| 5745 | 0.71 | - | family | 0.76 | -0.05 |
| 58643 | 0.76 | - | type | 0.64 | +0.12 |
| 60564 | 0.46 | - | family | 0.56 | -0.10 |
| 6128 | 0.60 | - | type | 0.55 | +0.05 |
| 645 | 0.71 | - | element | 0.54 | +0.17 |
| 65195 | 0.54 | - | modality | 0.51 | +0.03 |
| 6658 | 0.69 | - | family | 0.66 | +0.03 |
| 808 | 0.70 | - | family | 0.61 | +0.09 |
| 8384 | 0.64 | - | family | 0.56 | +0.07 |
| 8530 | 0.77 | - | type | 0.61 | +0.16 |
| 8772 | 0.62 | - | family | 0.56 | +0.06 |
| 9398 | 0.70 | - | type | 0.57 | +0.12 |
| P1 | 0.97 | - | family | 0.61 | +0.36 |
| P2 | 0.94 | - | family | 0.71 | +0.23 |
| P2_opus | 0.95 | - | family | 0.71 | +0.24 |
| P3 | 0.88 | - | type | 0.50 | +0.38 |
| P3_opus | 0.88 | - | type | 0.50 | +0.38 |
| P4 | 0.96 | - | family | 0.65 | +0.31 |
| P4_opus | 0.96 | - | family | 0.65 | +0.31 |
| P5 | 1.00 | - | type | 0.50 | +0.50 |
| P6 | 0.47 | - | type | 0.50 | -0.03 |
| P6_opus | 0.47 | - | type | 0.50 | -0.03 |
| P7 | 0.94 | - | family | 0.51 | +0.43 |

## 3. Wrong label

| feature | scored with description of | bal. acc. (wrong) | bal. acc. (own) |
|---|---|---|---|

## 4. Split leakage and blinding

- scenes / source videos shared between audit splits: {"feature_discovery&break_tests": {"scenes": 0, "sources": 0}, "feature_discovery&label_validation": {"scenes": 0, "sources": 0}, "feature_discovery&final_test": {"scenes": 0, "sources": 0}, "break_tests&label_validation": {"scenes": 0, "sources": 0}, "break_tests&final_test": {"scenes": 0, "sources": 0}, "label_validation&final_test": {"scenes": 0, "sources": 0}}
- examples taken from the wrong split: 0
- scenes used twice inside one feature's scoring sets: 0
- agent runs that opened (or tried to open) a file outside their own folder: 0 of 567
