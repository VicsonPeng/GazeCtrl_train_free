# GazeCtrl — Training-Free Gaze Redirection

Redirect where a person looks in a photo — **no model training, no fine-tuning**.
The pipeline segments the person, estimates a monocular depth map, and uses both
as a *3D-aware prompt* for Gemini's image-editing model, then composites the
edited person back into the original background.

This is "Path E" of a broader gaze-control research project — the approach that
worked well enough to become the main pipeline, after several earlier
warp/prompt-only approaches (Paths A–D) were tried and dropped.

## Example

| Before | After (redirected to look up and to the right) |
|---|---|
| ![before](assets/demo/before.png) | ![after](assets/demo/after.png) |

Generated with `manual_process_path_e.py`: SAM segments the person, a gaze
target is placed off to the side at a specific depth, and Gemini redirects
only her head/gaze — the background and clothing are left untouched, and the
gap left behind by the head turn is seamlessly repainted.

Photo: [Pexels](https://www.pexels.com/) (free-to-use license).

<details>
<summary>Intermediate pipeline outputs for this example</summary>

| Isolated person + gaze target (Image 1 sent to Gemini) | Depth map + target depth (Image 2 sent to Gemini) |
|---|---|
| ![isolated person](assets/demo/isolated_person.png) | ![isolated depth](assets/demo/isolated_depth.png) |

</details>

## Ablation: what each design choice actually buys you

The pipeline leans on four things: **person mask/isolation**, the **depth
value** attached to the gaze target, sending that target as a **visual
(image) marker** rather than a text description, and a **carefully worded
text prompt**. Each is tested below by changing only that one piece and
re-running the same photo, person, and (where applicable) the same 2D
target position.

### 1. The depth value is actually used — not decoration

Same photo, same red-dot **2D screen position**, only the *depth value*
assigned to that point changes (visualized as the ring's fill color on the
depth map — dark/purple = far, bright/yellow = near):

| Depth = far / "BEHIND the person" | Depth = near / "IN FRONT OF the person" | No depth image sent at all |
|---|---|---|
| ![depth far](assets/ablation/depth_far_visual.png) | ![depth near](assets/ablation/depth_near_visual.png) | *(single image, no depth reference)* |
| ![depth far result](assets/ablation/depth_far.png) | ![depth near result](assets/ablation/full.png) | ![no depth result](assets/ablation/no_depth_prompt.png) |

Same 2D point, two clearly different outcomes: told the target is *far
behind her*, she turns fully away — camera sees only the back of her
head, no face at all — to look toward it; told the exact same screen
position is *close, in front of her*, she only tilts her head/eyes up
toward it, a smaller and less committed motion. Remove the depth image
entirely and Gemini doesn't move her at all — a 2D point alone doesn't
tell it whether "behind" is even a possibility.

Getting the "BEHIND" case to actually commit to that took three rounds of
prompt tuning, each one revealing the previous wasn't specific enough
about the geometry: "turn around like your name was called" only got a
head-and-shoulders check over the shoulder (still front-on to the camera);
"back should face the camera" got a genuine turn, but she still turned her
head sideways enough to show a face in profile. `build_depth_aware_prompt`'s
`BEHIND` case now says explicitly that the camera must see *only* the back
of the head — no face, cheek, or profile at all — which is what finally
produced a clean result. That's the line shipped in both
`manual_process_path_e.py` and `dataset_pipeline.py`, not just used for
this demo.

### 2. A visual marker beats describing the target in words

| No visual prompt (text-only) | With visual prompt (red-dot marker, same designed prompt) |
|---|---|
| ![no visual prompt](assets/ablation/no_visual_prompt.png) | ![with visual prompt](assets/ablation/full.png) |

Getting the text-only version to point in the *same* direction as the
marker-guided one took real effort. A generic direction in words ("look up
and to her left/right") produced inconsistent results across repeated
runs — sometimes the wrong side entirely, since without a marker there's
no ground truth for which way "left/right" resolves once a profile pose is
involved. It only became reliable once the prompt named a specific visible
landmark in *this particular photo* ("the pine trees in the upper-right of
the background"). That's the real cost of skipping the visual prompt: not
that text can't work, but that making it work requires bespoke, per-image
wording tied to describable landmarks — the opposite of a marker you can
just click anywhere, including on featureless sky or a plain wall.

### 3. The designed text prompt keeps the edit contained

| Full method (mask + depth prompt + designed text) | Mask + depth prompt kept, but generic text |
|---|---|
| ![full](assets/ablation/full.png) | ![no designed prompt](assets/ablation/no_designed_prompt.png) |

Same two images, only the wording changes. The generic prompt ("look at
the red dot in image 2, which shows depth") still gets a head turn, but
loses control: a tree branch that doesn't exist in the source photo gets
hallucinated into the corner, and the red-dot marker isn't cleaned up
afterward. The designed prompt's explicit instructions (ignore current
gaze, keep the background pixels, don't move the marker) are doing real
work in keeping the edit contained to just the gaze.

> The leftover red-dot marker visible in a couple of the images above was a
> real bug at the time they were generated: Gemini doesn't always keep the
> marker exactly where it was told to, especially on large pose changes, so
> pasting its output back verbatim could leave a stray red dot in the final
> image. The pipeline now detects and blanks out marker-colored pixels by
> color (not fixed coordinates) before the repair pass, in both
> `manual_process_path_e.py` and `dataset_pipeline.py` (see
> `model_utils.remove_red_marker`), so this specific artifact no longer
> occurs regardless of which prompt/mask configuration is used.

### 4. Mask/isolation matters most with more than one person

*(pending — see below)*

## Beyond gaze: turning a person who has their back to the camera

The pipeline was designed for gaze redirection, but the same
mask + depth + prompt recipe generalizes further than expected — no
special-casing, just the standard tool with a target placed off to the
side at close (in-front-of-camera) depth:

| Before (facing away) | After (turned toward the camera) |
|---|---|
| ![before turnaround](assets/turnaround/before.png) | ![after turnaround](assets/turnaround/after.png) |

Since none of her face is visible in the source photo, any part of the
turned face Gemini reveals is to some degree **invented**, not
reconstructed — a meaningfully different claim than the gaze-redirection
demos above, which only ever reveal a face that's already at least
partially visible in the source image.

How much gets invented depends heavily on how far around you push the
turn, and that turned out to matter a lot for consistency. Pushing for a
full frontal turn (target placed right at the camera) worked, but
sometimes let Gemini take too much creative liberty — hair color, coat
texture, and even overall body scale could drift from the original. Aiming
for a partial turn instead (target placed off to the side, at roughly
head height, like the result above) reveals much less invented face while
keeping her hair, coat, and proportions fully intact — a better trade-off
if identity/wardrobe consistency matters more than seeing a full face.

## How it works

```
                 ┌────────────┐        ┌──────────────────┐
  input image ──▶│    SAM     │───────▶│   person mask     │
                 │ (point     │        └──────────────────┘
                 │  prompt)   │
                 └────────────┘

                 ┌────────────────────┐
  input image ──▶│  Depth-Anything-V2 │───────▶ depth map
                 └────────────────────┘

  user clicks: (1) the person  (2) the gaze target + a depth slider
                                  │
                                  ▼
        ┌───────────────────────────────────────────────┐
        │ isolate_person_and_depth()                     │
        │  Image 1 — person cut out on black, solid       │
        │            red dot at the gaze target           │
        │  Image 2 — full depth map, hollow red ring       │
        │            colored at the target's chosen depth  │
        └───────────────────────────────────────────────┘
                                  │
                                  ▼           (dual-image prompt describing
                        Gemini image edit      whether the target is in front
                        (gemini-3-pro-image)    of / behind / level with the
                                  │             person, in depth terms)
                                  ▼
              person redirected to look at the red dot
                                  │
                                  ▼
        composite onto the original background (cv2.add over
        the punched-out region) → black gaps where the person
        used to stand / now stands
                                  │
                                  ▼
        gap repair: 2nd Gemini pass ("fill only the black areas")
        or OpenCV TELEA inpainting (--repair inpaint)
                                  │
                                  ▼
                            final image
```

The key idea is that a single 2D red dot is ambiguous about *depth* — Gemini
can't tell if you want the person looking at something close or far away.
Passing a **second image** (the depth map) with the target rendered in the
matching depth color, plus a text prompt stating the target is "in front
of" / "behind" / "at the same depth as" the person, resolves that ambiguity
and produces much more consistent head/eye redirection.

## Repository layout

| File | Purpose |
|---|---|
| [model_utils.py](model_utils.py) | Lazy loaders for SAM, Depth-Anything-V2, L2CS-Net, and the Gemini API key/model config. Shared by everything below. |
| [manual_process_path_e.py](manual_process_path_e.py) | **Interactive, single image.** Click through the whole pipeline and inspect every intermediate output. Start here. |
| [dataset_pipeline.py](dataset_pipeline.py) | **Batch, folder of images.** Same pipeline, run over many images with a resumable, numbered-step output per sample + a JSON manifest. |
| [estimate_gaze_batch.py](estimate_gaze_batch.py) | Runs a gaze-estimation model (L2CS-Net by default) on the pipeline's output and records the angular error against the originally-requested gaze target. |
| [build_training_set.py](build_training_set.py) | Filters `dataset_pipeline.py` output by angular error and packages it into a flat `manifest.csv` — meant to feed a downstream model (e.g. a distilled ControlNet), not part of the training-free pipeline itself. |
| [eval_gt.py](eval_gt.py) | Builds an **evaluation set** for the training-based model: one mask + face click per photo, then gaze targets are auto-chosen so accepted samples spread evenly over yaw (full 360°) × pitch bins; human review in rounds. See "Evaluation-set GT" below. |

`sam_vit_h_4b8939.pth` (the SAM checkpoint) is auto-downloaded on first run and
is git-ignored — don't expect it to be in the repo.

## Setup

### 1. Directory layout

This repo depends on two external model repos that are **not** vendored here
(they're large, actively-maintained projects with their own weights). Clone
this repo, then clone the following as *sibling* directories:

```
some-folder/
├── training-free-path/        ← this repo
├── Depth-Anything-V2/         ← required
└── L2CS-Net/                  ← only required for estimate_gaze_batch.py
```

```bash
git clone https://github.com/VicsonPeng/GazeCtrl_train_free.git training-free-path
git clone https://github.com/DepthAnything/Depth-Anything-V2.git

# Only needed if you want to run the Phase 2 gaze-accuracy evaluation:
git clone https://github.com/Ahmednull/L2CS-Net.git
```

For L2CS-Net, also download `L2CSNet_gaze360.pkl` per [the L2CS-Net
README](https://github.com/Ahmednull/L2CS-Net) and place it at
`L2CS-Net/models/L2CSNet_gaze360.pkl`.

### 2. Python environment

```bash
cd training-free-path
pip install -r requirements.txt
```

### 3. Gemini API key

```bash
cp .env.example .env
# then edit .env and set GEMINI_API_KEY=...
```

### 4. Checkpoints

- **SAM (ViT-H, ~2.5 GB)** — auto-downloaded to `training-free-path/sam_vit_h_4b8939.pth`
  on first run.
- **Depth-Anything-V2 (ViT-S)** — auto-downloaded via `huggingface_hub` into
  `Depth-Anything-V2/checkpoints/` on first run.

Both downloads happen automatically the first time you run any script — no
manual step needed beyond having internet access and the sibling repo cloned.

## Usage

### 1. Single image (start here)

```bash
python manual_process_path_e.py --image path/to/photo.jpg
```

A window opens with three panels (original / depth / mask). Click once on the
person (SAM segments them), click again where they should look, adjust the
depth slider if needed, then confirm. You'll be asked before anything is sent
to Gemini. Results land in `e_results/<001, 002, ...>/`, including every
intermediate image and the exact prompt sent.

### 2. Batch over a folder of images

```bash
python dataset_pipeline.py --dataset path/to/images_folder
python dataset_pipeline.py --dataset path/to/images_folder --repair inpaint   # skip the 2nd Gemini call, use OpenCV inpainting instead
python dataset_pipeline.py --dataset path/to/images_folder --resume           # skip images already fully processed
python dataset_pipeline.py --dataset path/to/images_folder --files a.jpg b.jpg # only process specific files
python dataset_pipeline.py --dataset path/to/images_folder \
    --prompt-extra "Keep clothing and background unchanged."
```

Each image gets its own output folder (`e_results/<image_name>/`) containing
`01_depth.png` through `07_final.png`, `prompt.txt`, and `metadata.json`
(gaze target, chosen depth, computed 3D target-gaze vector, SAM mask coverage,
etc.). A top-level `manifest.json` aggregates every sample's metadata.

### 3. Evaluate how accurate the redirected gaze is

```bash
python estimate_gaze_batch.py --results-dir e_results --model l2cs
```

Runs a gaze-estimation model on each `07_final.png`, compares it against the
`target_gaze` computed during pipeline generation, and writes
`predicted_gaze` / `angular_error_deg` back into each `metadata.json`.
`--model` also supports `6drepnet` and `3dgazenet`, each of which needs its
own environment/weights (see the docstring at the top of the script).

### 4. Package a training-ready dataset

```bash
python build_training_set.py --results-dir e_results --output training_data --max-error 20
python build_training_set.py --results-dir e_results --dry-run   # just print stats, copy nothing
```

Keeps only samples under the angular-error threshold, copies the
isolated-person / final / background images into a flat structure, and writes
`manifest.csv` + `stats.json`.

### 5. Evaluation-set GT (for the training-based model)

```bash
python eval_gt.py prep                              # per photo: SAM mask + click the face (eye midpoint)
python eval_gt.py plan --round 1 --per-image 10     # pick targets from the least-filled bins (no API calls)
python eval_gt.py run --workers 3                   # Gemini edit; gap repair = inpaint while screening
python eval_gt.py review --round 1                  # y = OK (+ label), n = bad, r = reset label, s/b/q
python eval_gt.py stats                             # accepted count per yaw x pitch bin
python eval_gt.py gallery                           # HTML overview of everything -> ../eval_dataset/gallery/index.html
python eval_gt.py plan --round 2 --per-image 4      # next round favours bins that are still empty
python eval_gt.py label-source                      # label the gaze of the person in each source photo
python eval_gt.py repair-select                     # inspect inpaint gap fills, x = needs Gemini fix
python eval_gt.py repair --selected                 # Gemini gap repair for the marked views only (unrepair ID to revert)
python eval_gt.py repair-view                       # sent image | Gemini's full response | merged result
python eval_gt.py remerge --merge full              # recombine saved responses: feather (default) | full | gap
python eval_gt.py merge-select                      # per view: Gemini full image (1/g) or feather merge (2/f)
python eval_gt.py issue-tag --unpicked              # still bad? tag implausible / artifact / seam, paint the area, add a note
python eval_gt.py fix --show-prompt                 # targeted Gemini fix from the tags (--ref-original: send the source photo too)
python eval_gt.py fix-view                          # before | response | region blend; 1 region, 2 full, 3 revert (unfix ID)
python eval_gt.py finalize                          # export final/ as scenes of labelled views (no API calls)
python eval_gt.py face-check                        # insightface: flag label face points that are off the face
python eval_gt.py face-fix                          # move them (a = detected eyes, click = manual); target moves along
python eval_gt.py finalize
python eval_gt.py export-hf --repo user/GazeCtrl-Eval   # upload-ready HF folder + dataset card -> ../eval_dataset/release
```

To extend the set with an LLM agent (e.g. filling empty gaze bins), give it
[docs/AGENT_GUIDE_eval_dataset.md](docs/AGENT_GUIDE_eval_dataset.md).

The released set is [baki0115/GazeCtrl-Eval](https://huggingface.co/datasets/baki0115/GazeCtrl-Eval)
(50 scenes, 360 views, 2414 pairs); loader and evaluation script:
[GazeCtrl-Eval](https://github.com/VicsonPeng/GazeCtrl-Eval).

Data lives in `../eval_dataset/` (`raw/` in; `prep/`, `candidates/`,
`reviews.json`, `final/` out). Bins are 12 yaw (centred on −180…150, 30°
wide) × 3 pitch (down/level/up, ±45° max). Instead of sampling a random red
dot, `plan` picks a target direction and solves for the dot position + depth
that request it, so the label is exact by construction. Labels use the
training-based pipeline's convention (dx>0 image-right, dy>0 up, dz>0 toward
camera; yaw = atan2(dx, dz), pitch = asin(dy)) and are the *requested*
direction under the same pinhole/disparity model as `compute_target_gaze`
(Z ∝ 1/depth, f = 0.8·width), without that function's forward-hemisphere
clamp. The prompt adds an orientation clause sized to the requested yaw
(the stock BEHIND clause always asks for a full turn away, which would
contradict e.g. yaw 110°), and judges in front / behind from the depth ratio
rather than an absolute ±30 difference, which mislabels distant people.
Close-up faces near the image centre can't express near-frontal directions
with an on-screen dot; `plan` reports such infeasible bins.

Gemini often produces a good edit that doesn't land exactly on the requested
target. Rather than discard it, `review` lets the reviewer relabel it on the
result image before accepting: left click = target, right click = face/head
position in the result, mouse wheel / slider = target distance as a log2
ratio to the face's distance (converted to a depth value with the face depth
from `prep`). The label is recomputed live with the same geometry and shown
next to the requested direction. Accepted candidates store it as
`meta.json["label"]` with `source` = `requested` (untouched) or `manual`;
`stats`, `plan`, `gallery` and `finalize` all use this effective label, and
`final/manifest.*` records `label_source` plus the original request.
Source photos get their own manual gaze label (`label-source`, same
controls). `finalize` exports scenes, not (source, target) pairs: each
photo becomes `final/<image>/views/{orig,<cand>}.png` + `masks/…`, every
view with its own gaze label, so any two views of a scene form a pair in
either direction. `views.csv` lists views (`kind` = original / generated,
`label_source`, `repair`), `pairs.csv` every ordered pair with its angle,
`manifest.json` everything. Generated views use the Gemini gap repair when
`repair` produced one, else the screening inpaint; their masks are the
edited person's silhouette (dark clothing filled in, enclosed holes filled).

Repairs, in order of escalation: the thin rim of the gap is filled locally
and only real holes go to Gemini; its full response is saved and merged with
`feather` (holes plus the old person's fringe, tone and grain matched to the
surroundings, feathered edge), or taken whole where that looks better
(`merge-select`). Views still wrong get a targeted pass: the prompt is built
from the reviewer's tags and note, the painted area is outlined in red on a
second guide image, and the response is aligned and blended back inside that
area only. If Gemini copies the red outline into its output, the call is
retried without the guide. The fix always starts from the image before any
fix, so redoing it never stacks edits.

Edits often move the head while the label keeps the source face point.
`face-check` compares every label's face point with the eye midpoint from a
face detector; `face-fix` moves flagged points and shifts the target by the
same 2D offset, so the gaze arrow approved in review keeps its direction.

## Notes & limitations

- The pipeline is interactive by design (tkinter click UI) — there is no
  automatic "just pick the biggest person" mode; you always confirm the
  person and the gaze target yourself.
- Gemini's image-editing API is the bottleneck: it's rate-limited and
  occasionally returns `503`s. Both Gemini calls (gaze edit, gap repair)
  retry with backoff.
- Gap-repair quality depends on whichever method you pick: a second Gemini
  call produces the most seamless backgrounds but costs another API call;
  `--repair inpaint` (OpenCV TELEA) is free and instant but visibly weaker
  on complex backgrounds.
- Depth is *relative*, not metric — "in front of / behind" is inferred by
  comparing the depth value at the clicked target against the median depth
  inside the person's mask, not an absolute distance.
- Gemini's "black" isolated-person background is often not exactly (0,0,0) —
  faint compression-like noise can cover a large fraction of it. Both
  `manual_process_path_e.py` and `dataset_pipeline.py` composite through
  `model_utils.composite_onto_background`: a low threshold (max channel > 8)
  plus blob-size filtering instead of a high threshold, every sizeable blob
  kept (not only the largest), small enclosed holes filled, the silhouette
  edge pulled in 2 px to drop Gemini's dark fringe, and an explicit gap mask
  (old person area − new person) that both repair passes use instead of
  "pixel == 0", restricting the Gemini repair to those pixels.
  An earlier version (brightness > 20, largest blob only, HSV hue test for
  the red dot) blacked out part of the person in 155 of 216 eval outputs:
  whole heads were dropped when another person's arm split the subject in
  two, dark hair/clothing became holes, and warm skin was erased as "red
  marker". The marker is now detected as a compact near-pure-red blob of
  120–4000 px. `python eval_gt.py recomposite` rebuilds composites from the
  saved Gemini outputs without API calls.

## License

No license has been declared yet for this repository — treat the code as
research/reference material. Open an issue if you'd like to use it under a
specific license.
