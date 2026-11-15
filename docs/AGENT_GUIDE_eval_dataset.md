# Agent guide: extending the GazeCtrl-Eval dataset with the training-free pipeline

This guide is for an LLM coding agent that has to generate more data for the
GazeCtrl-Eval evaluation set, mainly to **fill the gaze directions that are
missing or sparse**. It explains the pipeline, the data layout, the exact
commands, and which steps need a human. Read it fully before running anything.

Published dataset: <https://huggingface.co/datasets/baki0115/GazeCtrl-Eval>
(50 scenes, 360 views, 2414 pairs at the time of writing).

---

## 1. What the pipeline does

Every **scene** is one photo with one target person. A **view** is a version of
that photo in which the person looks in a labelled 3D direction. View `orig` is
the untouched photo; the others are edits.

For each new view:

1. **plan** picks a gaze direction (yaw, pitch) and solves for a 3D target
   point: a red-dot pixel position plus a depth value (0–255, larger = nearer).
2. The person is cut out (SAM mask from `prep`), a red dot is drawn at the target,
   and a depth image is built. Gemini (`gemini-3-pro-image-preview`) gets both
   images plus a text prompt and redraws the person looking at the dot.
3. The edited person is **composited** back onto the original photo. The pixels the
   old pose covered and the new one does not are a "gap". The gap is filled
   with OpenCV inpainting for screening.
4. A **human reviews** each edit: accept or reject, and when the person looks
   somewhere other than the dot, they **move the label** to where the person
   really looks. The label is a human judgement, not the requested direction.
5. Accepted views get a better gap fill (Gemini repair) and, if still flawed,
   a targeted fix. Face points are checked against a face detector. Then the
   data is exported.

Gaze convention (used everywhere): unit vector `(dx, dy, dz)` in camera space,
`dx > 0` image right, `dy > 0` up, `dz > 0` toward the camera.
`yaw = atan2(dx, dz)` (0 = at the camera, ±180 = away from it),
`pitch = asin(dy)`. Pinhole model, focal length = 0.8 × image width.

Bins: 12 yaw bins centred on −180, −150, …, 150 (30° wide) × 3 pitch bins
(down < −15°, level, up ≥ 15°; pitch beyond ±45° counts as down/up).

## 2. Where the gaps are

Run `python eval_gt.py stats` for the live numbers. At release time (all 360 views):

| pitch \ yaw | −180 | −150 | −120 | −90 | −60 | −30 | 0 | 30 | 60 | 90 | 120 | 150 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| up | 3 | 4 | 8 | 4 | 19 | 9 | 9 | 9 | 29 | 16 | 7 | 5 |
| level | 4 | 3 | 14 | 49 | 21 | 4 | 12 | 4 | 16 | 38 | 6 | 6 |
| down | **0** | **0** | **0** | 9 | 9 | 13 | 4 | 8 | 10 | 5 | 3 | **0** |

Priorities:

1. The 4 empty bins: looking **down and away** (yaw −180, −150, −120, +150).
2. Back and back-oblique views in general (|yaw| ≥ 105°: only 63 of 360).
3. Frontal views (|yaw| < 30°: 44) and the thin level bins at yaw ±30.

`plan` already fills the least-filled bins first, so the default behaviour
targets these gaps. It reports bins that cannot be expressed for a photo (for
example, a close-up face near the image centre cannot look "frontal" at an
on-screen dot). Do not force those.

Expect a lower acceptance rate for back views: about 67% of all edits were
accepted overall, and full turns away from the camera fail more often.

## 3. Setup on the other machine

The machine already has the working data folder `eval_dataset/`. Do not
recreate it, and do not delete or overwrite anything in it.

```
some-folder/
├── training-free-path/     git clone https://github.com/VicsonPeng/GazeCtrl_train_free.git training-free-path
├── Depth-Anything-V2/      git clone https://github.com/DepthAnything/Depth-Anything-V2.git
└── eval_dataset/           existing data (raw/, prep/, candidates/, reviews.json, final/, ...)
```

`eval_gt.py` uses `../eval_dataset` by default. If the data is elsewhere, pass
`--data <path>` **before** the subcommand: `python eval_gt.py --data D:/x/eval_dataset stats`.

```bash
cd training-free-path
pip install -r requirements.txt
pip install insightface onnxruntime      # only for face-check
```

- **Gemini key:** `training-free-path/.env` must contain `GEMINI_API_KEY=...`.
  `.env` is git-ignored, so it is **not** in the clone. The human must put it
  there; copy `.env.example` as a template. Never print, log or commit the key.
- **Checkpoints:** SAM ViT-H (~2.5 GB) and Depth-Anything-V2 ViT-S download
  automatically on first use. insightface downloads `buffalo_l` (~280 MB) on
  first `face-check`.
- **Windows:** use the Python of the conda env where the requirements are
  installed. A bare `python` can be the Microsoft Store stub, which exits with code 49.
  If a Windows policy blocks a torch DLL ("Application Control policy has
  blocked this file"), stop and tell the human; it cannot be fixed from code.
- **GUI steps** use tkinter windows on the local display. They will not work
  over SSH without a display, so the human runs them at the machine.

Sanity check before spending money:

```bash
python eval_gt.py stats          # must list the existing accepted views per bin
```

If it shows nothing, the `--data` path is wrong.

## 4. Data layout (inside `eval_dataset/`)

```
raw/<scene>.jpg                    source photos (50, Pexels)
prep/<scene>/image.png, mask.png, depth_norm.png, depth_color.png, prep.json
                                   prep.json: face_px, head_r, face_depth, sam_points/labels,
                                   source_label (manual gaze label of the original photo)
candidates/<scene>/<cand_id>/      one generated view; cand_id = r<round>_<nn>
    meta.json                      requested target + gaze, status, "label" (the human label)
    04a_isolated_person.png, 04b_isolated_depth.png, prompt.txt
    05_gemini_raw.png              Gemini's edit (person on black)
    06_composite_unfilled.png      edit pasted on the photo, gap black
    06b_gap_mask.png               the gap
    07_final_inpaint.png           screening gap fill (OpenCV)
    08_*                           Gemini gap repair (sent, response, holes, merged result)
    09_*                           targeted fix (input, region, response, result)
reviews.json                       verdict per "<scene>/<cand_id>": ok / bad
repair_selection.json              views marked for Gemini repair
issues.json                        problem tags for the targeted fix
face_check.json                    face-detector comparison
final/                             export (finalize): scenes of views + masks + labels
release/                           Hugging Face folder (export-hf)
```

The image used for a view is chosen in this order: `09_final_fix.png`, then
`08_final_gemini.png`, then `07_final_inpaint.png`.

## 5. The workflow

**[A]** = the agent runs it. **[H]** = a human must do it in a GUI window. When
you reach an [H] step, stop and give the human the exact command and what to do;
continue only after they confirm. Never edit `reviews.json`, `meta.json` labels,
`repair_selection.json` or `issues.json` by hand to skip a human step.

Use a **new round number** each time (round 1 is taken). Check the existing rounds
in `candidates/*/` (`r1_*`, `r2_*`, ...) and use the next one; below it is `2`.

### Step 1 [A] plan

```bash
python eval_gt.py stats
python eval_gt.py plan --round 2 --per-image 4
# optional: restrict to scenes that suit back/down views (full body, space around the person)
python eval_gt.py plan --round 2 --per-image 6 --images vaca2 sport1 natu3
```

No API calls. Read its report: number of candidates (= Gemini calls on `run`)
and infeasible bins. Picking scenes: back views work best with people who are
not cut off at the frame edge and have background space behind them.

### Step 2 [A] run (Gemini, costs money)

```bash
python eval_gt.py run --round 2 --limit 3 --yes     # trial: 3 calls, check the outputs
python eval_gt.py run --round 2 --workers 3 --yes   # the rest
```

Re-running retries failed candidates only. On 429 / 503 errors, use `--workers 1`.
Each call is one Gemini image edit (paid). Report the number of calls made.

### Step 3 [H] review + relabel

```bash
python eval_gt.py review --round 2
```

Human controls: left click = target, right click (hold) = face position in the
result, wheel/slider = target distance, `y` = accept (saves the label),
`n` = reject, `r` = reset, `s` skip, `b` back, `q` quit.

Then [A] `python eval_gt.py stats` and `python eval_gt.py gallery`
(HTML at `eval_dataset/gallery/index.html`). If bins are still empty, repeat
steps 1–3 with the next round number.

### Step 4 gap repair

```bash
python eval_gt.py repair-select                     # [H] x = needs Gemini repair, space = ok
python eval_gt.py repair --selected --yes           # [A] Gemini repair of the marked views only
python eval_gt.py repair-view                       # [H] optional: look at what Gemini returned
python eval_gt.py merge-select                      # [H] 1/g = Gemini full image, 2/f = feather merge
```

Always pass `--selected` or `--ids` to `repair`. A bare `repair` would also
send every older accepted view that intentionally kept its inpaint fill.

### Step 5 targeted fix (only for views still flawed)

```bash
python eval_gt.py issue-tag --ids <scene/cand> ...  # [H] tag 1 implausible / 2 artifact / 3 seam, paint the area, note
python eval_gt.py fix --show-prompt --yes           # [A] one Gemini call per tagged view
python eval_gt.py fix-view                          # [H] 1 region blend / 2 full / 3 revert
```

`fix` warns about views that are painted but have no tag; those are skipped. If an
object was lost in the first edit (e.g. a glass in the hand), `fix --ids <id>
--ref-original` also sends the source photo as a reference.

### Step 6 [A] export + checks

```bash
python eval_gt.py finalize
python eval_gt.py face-check                        # flags face points off the detected face
python eval_gt.py face-fix                          # [H] a = use detected eyes, click = set, space = save
python eval_gt.py finalize
python eval_gt.py export-hf --repo baki0115/GazeCtrl-Eval   # -> eval_dataset/release/
```

Then run your own checks on `eval_dataset/final/` and report the findings to the
human. These are the checks used for v1; most flags turned out to be false
positives, so look at crops before calling something a defect:

| check | rule of thumb | typical false positives |
|---|---|---|
| unfilled holes | blobs of pure black (max channel ≤ 3) ≥ 40 px **outside** the view's person mask, where the original photo is not dark | dark backgrounds |
| marker / guide leaks | new blobs of pure red (R ≥ 160, G,B ≤ 80) ≥ 300 px that are not in the original | red clothing, orange hair, flowers |
| mask sanity | view mask area > 2.5 × source person mask (finalize already re-segments these with SAM) | — |
| face point | label face point > 0.5 face sizes from the detected eye midpoint (face-check) | another person's face overlapping the mask |
| export integrity | every accepted candidate exported once; `pairs.csv` = Σ n(n−1) per scene; gaze vectors unit length; yaw/pitch consistent with (dx, dy, dz) | — |

Small local defects can be fixed without the API (copy the original photo's
pixels where the scene did not move, or OpenCV inpaint) by writing the result as
a targeted fix (`09a_input.png`, `09c_region.png`, `09d_response.png`,
`09_fix.json` with a `"touchup"` note, then `write_fix_result(d, "region")`), so
`unfix` can revert it. Get the human's OK before changing images.

### Step 7 [H decides] publish

Uploading changes a public dataset. Ask the human before uploading. When approved,
upload the whole `release/` folder with
`huggingface_hub.HfApi().upload_large_folder(folder_path=..., repo_id="baki0115/GazeCtrl-Eval", repo_type="dataset")`.
It is resumable. A plain `upload_folder` once hung for hours on this dataset.
Verify afterwards by loading it: `load_dataset("baki0115/GazeCtrl-Eval", split="train")`.

## 6. Rules and pitfalls

- **Never run `recomposite` on accepted views.** It rebuilds composites and
  deletes their `08_final_gemini.png` / `09_final_fix.png`. If needed at all, use
  `--round <new round>`.
- `remerge` without `--ids` changes every repaired view. It keeps the choices
  made in `merge-select`, but still avoid it unless asked.
- Never reuse a round number. `plan` skips images that already have that round.
  **Never pass `--force`** once a round has been run: candidate ids restart at
  `r<round>_00`, so it overwrites that round's plans and their metadata. To add
  more, plan the next round number.
- Do not "correct" labels from a gaze estimator. Labels are human judgements made in
  `review`; the dataset card says so.
- Do not change the prompt wording, model, bins, focal length or compositing
  thresholds. New views must be comparable with the existing 310.
- `run`, `repair`, `fix` cost money (one call per view, plus retries). There is no
  budget limit, but always report how many calls were made and why.
- The human inspects the GUI windows. Keep messages to the human short: the command,
  what to press, what to look for.
- Commit code changes to the repo with clear messages. Never commit
  `eval_dataset/`, images, checkpoints or `.env`.

## 7. What to report back

- rounds run, candidates planned / generated / accepted, Gemini calls (edit, repair, fix)
- the new bin table (`stats`) next to the old one, and which gaps remain
- checks run, what was flagged, what was a real defect and how it was fixed
- whether `release/` was rebuilt and whether it was uploaded

## 8. Code map (`eval_gt.py`)

| function | what it does |
|---|---|
| `solve_target` | (yaw, pitch) → red-dot pixel + depth, or None if not expressible |
| `gaze_from_target` | face px + target px + depths → gaze vector (the label geometry) |
| `build_eval_prompt` | prompt with the orientation clause sized to the yaw |
| `run_one` / `write_composite` | Gemini edit, composite, gap mask, inpaint |
| `composite_onto_background` (model_utils) | foreground extraction from Gemini's output, red-marker removal |
| `split_gap`, `blend_repair`, `merge_repair` | gap repair: rim locally, holes by Gemini, feather merge |
| `build_fix_prompt`, `guide_leaked`, `blend_region` | targeted fix |
| `label_of`, `gt_image` | the effective label and image of a view |
| `cmd_finalize`, `view_person_mask`, `sam_view_mask` | export, view masks (SAM fallback) |
| `cmd_export_hf` | Hugging Face folder + dataset card |
