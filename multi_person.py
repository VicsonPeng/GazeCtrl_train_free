"""
Multi-person extension of the eval set: in an existing single-person view
(person A already edited to gaze direction v), turn other people in the
photo to the same gaze direction v, so a model that edits several people at
once can be tested.

    python multi_person.py prep-people            # click the other people per scene (SAM)
    python multi_person.py plan --release DIR     # one job per base view + person subset
    python multi_person.py run --workers 3        # Gemini, one person at a time

No red-dot target: Gemini gets a guide image (A shaded green, the person to
edit shaded blue) and the clean photo, and is asked to make the blue person
look the same way as the green one, on the clean photo (a response that keeps
the guide colours is retried once). Each response is blended back inside that
person's area only; A and
the people already edited are protected. Labels of the edited people are A's
gaze vector, marked "temp" (to be relabelled).

Data: <data>/prep/<scene>/persons.json + persons/<pid>_mask.png,
      <data>/multi/<scene>/<job>/job.json + step files + final.png
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gt as E  # noqa: E402

ell = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


# ── people per scene ─────────────────────────────────────────────────────────

def persons_of(store, scene):
    p = store.prep / scene / "persons.json"
    return json.loads(p.read_text(encoding="utf-8"))["persons"] if p.exists() else []


def save_persons(store, scene, persons):
    p = store.prep / scene / "persons.json"
    p.write_text(json.dumps({"persons": persons}, indent=2), encoding="utf-8")


class _CachedImage:
    """Predictor proxy: segment the clean photo whatever image the UI shows,
    and encode it only once per scene."""
    def __init__(self, predictor, clean_rgb):
        self.p, self.clean, self.done = predictor, clean_rgb, False

    def set_image(self, _):
        if not self.done:
            self.p.set_image(self.clean)
            self.done = True

    def predict(self, *a, **k):
        return self.p.predict(*a, **k)


def overlay(image, masks, color):
    out = image.copy()
    for i, m in enumerate(masks):
        sel = m > 0
        out[sel] = (0.55 * out[sel] + 0.45 * np.array(color)).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, color, 3)
    return out


def cmd_prep_people(store, args):
    """
    Per scene, click every other person who may be edited (one at a time):
    SAM mask + face point, as in `eval_gt.py prep`. The original target is
    shaded green, people already added blue. Press k when there is nobody
    left in this scene; Esc to quit (progress is kept).
    """
    from model_utils import load_sam_predictor
    names = args.images or store.prepped_names()
    todo = [n for n in names if args.redo or not (store.prep / n / "persons.json").exists()]
    print(f"[Prep people] {len(todo)} scene(s).")
    if not todo:
        return
    sam = load_sam_predictor()
    for si, name in enumerate(todo):
        image, target_mask, depth_norm, _ = store.load_prep_arrays(name)
        proxy = _CachedImage(sam, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        persons = [] if args.redo else persons_of(store, name)
        (store.prep / name / "persons").mkdir(exist_ok=True)
        while True:
            done_masks = [cv2.imread(str(store.prep / name / p["mask"]), 0) for p in persons]
            shown = overlay(overlay(image, [target_mask], (0, 200, 0)), done_masks, (255, 120, 0))
            title = (f"[{si + 1}/{len(todo)}] {name}: person {len(persons) + 1}  "
                     f"(green = original target, blue = added; k = nobody else in this scene)")
            res = E.prep_ui(shown, proxy, title)
            if res == "quit":
                save_persons(store, name, persons) if persons else None
                print("[Prep people] Quit.")
                return
            if res is None:
                break
            pid = f"p{len(persons) + 1}"
            mask = res["mask"]
            cv2.imwrite(str(store.prep / name / "persons" / f"{pid}_mask.png"), mask)
            r = E.head_radius(mask, res["face_px"])
            persons.append({"pid": pid, "mask": f"persons/{pid}_mask.png",
                            "face_px": list(res["face_px"]), "head_r": round(r, 1),
                            "face_depth": round(E.face_depth_at(depth_norm, mask, res["face_px"], r), 2),
                            "sam_points": [list(p) for p in res["points"]], "sam_labels": res["labels"]})
            save_persons(store, name, persons)
            print(f"  {name}: {pid} saved")
        save_persons(store, name, persons)
        print(f"  {name}: {len(persons)} other person(s)")


# ── jobs ─────────────────────────────────────────────────────────────────────

def direction_words(yaw, pitch):
    a = abs(yaw)
    side = "to the right side of the image" if yaw > 0 else "to the left side of the image"
    if a < 20:
        h = "toward the camera"
    elif a < 75:
        h = f"partly turned {side}"
    elif a < 105:
        h = f"in profile, looking {side}"
    elif a < 150:
        h = f"turned away from the camera, toward the back and {side}"
    else:
        h = "fully away from the camera"
    v = "upward" if pitch > 15 else "downward" if pitch < -15 else "level"
    return f"{h}, {v}"


def cmd_plan(store, args):
    """
    One job per (base view, subset of the other people). Base views come from
    the published release (images, masks and manifest_g3d labels). With one
    other person the subset is that person; with more, each base view gets the
    whole group and, alternately, a random smaller subset (so tests cover
    editing some but not all people). No API calls.
    """
    rel = Path(args.release)
    man = json.loads((rel / "manifest_g3d.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    root = store.root / "multi"
    n = 0
    for sc in man["scenes"]:
        name = sc["image"]
        others = [p["pid"] for p in persons_of(store, name)]
        if not others:
            continue
        for i, v in enumerate(v for v in sc["views"] if v["kind"] == "generated"):
            subsets = [others]
            if len(others) >= 2 and i % 2 == 1:
                k = rng.randint(1, len(others) - 1)
                subsets = [sorted(rng.sample(others, k))]
            for sub in subsets:
                job = f"{v['view_id']}__{'-'.join(sub)}"
                d = root / name / job
                if (d / "job.json").exists() and not args.force:
                    continue
                d.mkdir(parents=True, exist_ok=True)
                g = {k: v[k] for k in ("dx", "dy", "dz", "yaw_deg", "pitch_deg")}
                (d / "job.json").write_text(json.dumps({
                    "scene": name, "category": sc["category"], "base_view": v["view_id"],
                    "base_file": str(rel / v["file"]), "base_mask": str(rel / v["mask"]),
                    "reference_face_px": v["face_px"], "gaze": g,
                    "edit": sub, "others": others, "status": "planned"}, indent=2), encoding="utf-8")
                n += 1
    print(f"[Multi plan] {n} job(s) -> {root}  (Gemini calls on run = sum of people per job)")


PROMPT = (
    "You are given two images of the same photograph. Image 1 is a guide: the person shaded and "
    "outlined in GREEN is the reference person, and the person shaded and outlined in BLUE is the "
    "person to edit. Image 2 is the original photograph without any marks.\n"
    "Edit Image 2: change the gaze of the BLUE person so that they look in the same direction as "
    "the GREEN person - turn their head and eyes so their line of sight is parallel to the green "
    "person's (for reference, the green person looks {words}).\n"
    "Keep the blue person's identity, face, hairstyle, clothing, body and position; change only "
    "the head orientation and eye direction, and the neck or shoulders only as much as a natural "
    "head turn needs. Do not change the green person, anyone else, the background, lighting, "
    "framing or colours. The green and blue colours and outlines exist only in the guide image: "
    "they must NOT appear in your output. Return the whole edited Image 2 at the same aspect ratio.")

GREEN, BLUE = (0, 200, 0), (255, 90, 0)                 # BGR


def guide_image(image, ref_mask, edit_mask, alpha=0.35):
    """The photo with the reference person shaded/outlined green and the person to edit blue."""
    out = image.copy()
    t = max(3, int(round(max(image.shape[:2]) / 350)))
    for m, c in ((ref_mask, GREEN), (edit_mask, BLUE)):
        sel = m > 0
        out[sel] = ((1 - alpha) * out[sel] + alpha * np.array(c)).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, c, t)
    return out


def guide_leaked(before, after, region):
    """True if the response kept the guide colours: inside the edit area, many more strongly
    blue or green pixels than the input had."""
    def strong(im):
        b, g, r = [im[..., i].astype(int) for i in range(3)]
        blue = (b > 120) & (b - np.maximum(g, r) > 70)
        green = (g > 120) & (g - np.maximum(b, r) > 70)
        return blue | green
    sel = cv2.dilate(region, ell(15)) > 0
    n0, n1 = strong(before)[sel].sum(), strong(after)[sel].sum()
    return n1 - n0 > max(400, 0.03 * sel.sum())


def cut_out(image, mask):
    out = np.zeros_like(image)
    out[mask > 0] = image[mask > 0]
    x, y, w, h = cv2.boundingRect(mask)
    p = int(0.08 * max(w, h))
    H, W = mask.shape
    return out[max(0, y - p):min(H, y + h + p), max(0, x - p):min(W, x + w + p)]


def run_job(store, d, model=None, tag=""):
    job = json.loads((d / "job.json").read_text(encoding="utf-8"))
    cur = cv2.imread(job["base_file"])
    ref_mask = cv2.imread(job["base_mask"], 0)
    H, W = cur.shape[:2]
    protected = cv2.dilate(ref_mask, ell(7))
    words = direction_words(job["gaze"]["yaw_deg"], job["gaze"]["pitch_deg"])
    prompt = PROMPT.format(words=words)
    persons = {p["pid"]: p for p in persons_of(store, job["scene"])}
    steps = []
    for k, pid in enumerate(job["edit"], 1):
        p = persons[pid]
        m = cv2.imread(str(store.prep / job["scene"] / p["mask"]), 0)
        r = max(15, int(0.5 * p["head_r"]))
        region = cv2.dilate(m, ell(2 * r + 1)) & cv2.bitwise_not(protected)
        guide = guide_image(cur, ref_mask, m)
        resp = E.gemini_fix([guide, cur], prompt, model=model)
        if resp is not None and guide_leaked(cur, resp, region):
            leaks = job.setdefault("guide_leaks", [])
            leaks.append(pid)
            resp = E.gemini_fix([guide, cur], prompt, model=model)   # one retry
            if resp is not None and guide_leaked(cur, resp, region):
                resp = None
        if resp is None:
            job.update(status="failed", error=f"no usable Gemini image at {pid} (none, or guide colours kept)")
            (d / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
            return False
        out = E.blend_region(cur, resp, region)
        out[protected > 0] = cur[protected > 0]          # never touch A or people already edited
        cv2.imwrite(str(d / f"{tag}step{k}_{pid}_input.png"), cur)
        cv2.imwrite(str(d / f"{tag}step{k}_{pid}_guide.png"), guide)
        cv2.imwrite(str(d / f"{tag}step{k}_{pid}_response.png"), resp)
        cv2.imwrite(str(d / f"{tag}step{k}_{pid}_region.png"), region)
        cv2.imwrite(str(d / f"{tag}step{k}_{pid}_result.png"), out)
        protected = cv2.bitwise_or(protected, cv2.dilate(region, ell(5)))
        steps.append({"pid": pid, "region_px": int(cv2.countNonZero(region))})
        cur = out
    cv2.imwrite(str(d / f"{tag}final.png"), cur)
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    if tag:                                   # model comparison run: keep the job's own result
        job.setdefault("trials", {})[tag.rstrip("_")] = {"model": model, "steps": steps, "time": now}
        (d / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
        return True
    job.update(status="done", error=None, prompt=prompt, steps=steps, time=now, model=model or "default",
               labels={pid: {"gaze": job["gaze"], "face_px": persons[pid]["face_px"],
                             "source": "temp",
                             "note": "TEMPORARY: reference person's gaze vector; relabel with gaze3d + manual"}
                       for pid in job["edit"]})
    (d / "job.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    return True


def jobs(store, status=None, ids=None):
    out = []
    for p in sorted((store.root / "multi").glob("*/*/job.json")):
        j = json.loads(p.read_text(encoding="utf-8"))
        key = f"{j['scene']}/{p.parent.name}"
        if (status is None or j["status"] in status) and (not ids or key in ids):
            out.append((p.parent, j, key))
    return out


def cmd_run(store, args):
    todo = jobs(store, status={"planned", "failed"}, ids=args.ids)
    if args.limit:
        todo = todo[:args.limit]
    calls = sum(len(j["edit"]) for _, j, _ in todo)
    print(f"[Multi run] {len(todo)} job(s) -> {calls} Gemini call(s), {args.workers} worker(s).")
    if not todo or (not args.yes and input("Proceed? (y/N): ").strip().lower() not in ("y", "yes")):
        return
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_job, store, d, args.model): key for d, _, key in todo}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                good = f.result()
            except Exception as e:
                print(f"  {futs[f]}: {e!r}")
                good = False
            ok += good
            fail += not good
            print(f"  [{i}/{len(todo)}] {futs[f]}: {'done' if good else 'FAILED'}")
    print(f"[Multi run] done {ok}, failed {fail}. Re-run to retry failures.")


def cmd_verdict(store, args):
    """Store the human review ({"ok": [...], "bad": [...]}, keys "<scene>__<job>")."""
    v = json.loads(Path(args.file).read_text(encoding="utf-8"))
    want = {k: "ok" for k in v.get("ok", [])} | {k: "bad" for k in v.get("bad", [])}
    n = 0
    for d, j, _ in jobs(store):
        key = f"{j['scene']}__{d.name}"
        if key in want:
            j["review"] = want.pop(key)
            (d / "job.json").write_text(json.dumps(j, indent=2, ensure_ascii=False), encoding="utf-8")
            n += 1
    print(f"[Multi verdict] set on {n} job(s); unknown keys: {sorted(want) or 'none'}")


def cmd_masks(store, args):
    """SAM mask of every edited person on the result image (head turned -> old mask is off)."""
    todo = [(d, j) for d, j, _ in jobs(store, status={"done"}) if j.get("review") == "ok"]
    n = 0
    for i, (d, j) in enumerate(todo, 1):
        final = None
        info = {p["pid"]: p for p in persons_of(store, j["scene"])}
        for pid in j["edit"]:
            out = d / f"mask_{pid}.png"
            if out.exists() and not args.redo:
                continue
            if final is None:
                final = cv2.imread(str(d / "final.png"))
            ref = cv2.imread(str(store.prep / j["scene"] / info[pid]["mask"]), cv2.IMREAD_GRAYSCALE)
            m = E.sam_view_mask(final, info[pid], j["labels"][pid]["face_px"], ref)
            cv2.imwrite(str(out), m)
            n += 1
        print(f"  [{i}/{len(todo)}] {j['scene']}/{d.name}", flush=True)
    print(f"[Multi masks] {n} mask(s) written.")


EXPORT_README = """# multi_person/ — multi-person gaze edits (gaze3d-filtered, reviewed)

Ground truth for editing **several people at once**. Every item starts from an existing
single-person view of the main set, `views/<scene>/<base_view>.png`: the scene's target
person (the *reference*) already looks in the labelled direction `g`. Other people were
then edited with Gemini to look in the same 3D direction. Instruction to test:
"make persons <edited> look in direction `target`", input = the base view, output = `gt`.

__STATS__

Filtering: each edited person was measured with [gaze3d](https://github.com/idiap/gaze3d)
and accepted or rejected by a human looking at before/after crops with the measured and
target directions drawn. __POLICY__

## Files

```
index.json                       one entry per item (key = <scene>__<base_view>__<edited pids>)
gt/<key>.png                     ground-truth image (all edited persons turned)
masks/<key>/<pid>.png            person mask in the gt image (SAM, re-segmented after the edit)
input_masks/<scene>/<pid>.png    the same person's mask in the input (unedited) photo
```

`index.json` entry:

```
scene, category, base_view, input  (= views/<scene>/<base_view>.png on main)
gt, size [W,H]
reference  {face_px, gaze}        the scene's target person, unchanged by this edit;
                                  gaze = the base view's label in manifest.json
edited     {pid: {target, measured, label, label_source, face_px, mask, input_mask,
                  off_deg, moved_deg}}
           target   = the direction the person was asked to look (= reference gaze)
           measured = gaze3d on the gt image
           label    = what to score against: target, unless the person missed it and was
                      kept with their own direction (label_source "gaze3d own")
others_unedited [pids]           people in the photo who were not touched
```

Convention as in the rest of the dataset: dx > 0 right, dy > 0 up, dz > 0 toward the camera.
gaze3d is also used to score methods on this set, so `measured` labels carry the same
caveat as the `gaze3d confirmed` views in the main set.
"""


def replay_kept(d, job, keep):
    """
    Re-run the blending of the kept persons only, from the base view, with the
    Gemini responses and regions saved at run time: the result is what the job
    would have produced had only `keep` been edited (no Gemini call, no paste-back
    seam). Dropped persons are never regenerated; only the feather of a kept
    neighbour's blend can touch their edge, as it would in any edit.
    """
    cur = cv2.imread(job["base_file"])
    protected = cv2.dilate(cv2.imread(job["base_mask"], 0), ell(7))
    for k, pid in enumerate(job["edit"], 1):
        if pid not in keep:
            continue
        resp = cv2.imread(str(d / f"step{k}_{pid}_response.png"))
        region = cv2.imread(str(d / f"step{k}_{pid}_region.png"), 0)
        out = E.blend_region(cur, resp, region)
        out[protected > 0] = cur[protected > 0]
        protected = cv2.bitwise_or(protected, cv2.dilate(region, ell(5)))
        cur = out
    return cur


def cmd_export(store, args):
    """Release folder for the reviewed multi-person items (see EXPORT_README)."""
    v = json.loads(Path(args.verdicts).read_text(encoding="utf-8"))
    keep, drop = set(v.get("keep", [])), set(v.get("drop", []))
    g3d = json.loads(Path(args.g3d).read_text(encoding="utf-8"))["jobs"]
    out = Path(args.out)
    if out.exists():
        import shutil
        shutil.rmtree(out)
    (out / "gt").mkdir(parents=True)
    index, n_people, dropped_jobs, undecided = {}, 0, [], []
    for d, j, _ in jobs(store, status={"done"}):
        if j.get("review") != "ok":
            continue
        key = f"{j['scene']}__{d.name}"
        ids = {pid: f"{key}--{pid}" for pid in j["edit"]}
        und = [i for i in ids.values() if i not in keep and i not in drop]
        if und:
            undecided += und
            continue
        missed = [pid for pid, i in ids.items() if i in drop]
        if missed and (args.partial == "drop-job" or len(missed) == len(ids) and args.partial == "replay"):
            dropped_jobs.append(key)
            continue
        replay = bool(missed) and args.partial == "replay"
        okp = [pid for pid in j["edit"] if pid not in missed]
        src_key = key
        if replay:
            key = f"{j['scene']}__{j['base_view']}__{'-'.join(okp)}"
        g = j["gaze"]
        target = [g["dx"], g["dy"], g["dz"]]
        info = {p["pid"]: p for p in persons_of(store, j["scene"])}
        edited = {}
        for pid in (okp if replay else j["edit"]):
            m = g3d[src_key]["persons"][pid]
            meas = m["after"]["gaze"] if m.get("after") else None
            hit = pid not in missed
            if not hit and meas is None:
                dropped_jobs.append(key)   # missed and unmeasured: no usable label
                edited = None
                break
            (out / "masks" / key).mkdir(parents=True, exist_ok=True)
            (out / "input_masks" / j["scene"]).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "masks" / key / f"{pid}.png"), cv2.imread(str(d / f"mask_{pid}.png")))
            im = out / "input_masks" / j["scene"] / f"{pid}.png"
            if not im.exists():
                cv2.imwrite(str(im), cv2.imread(str(store.prep / j["scene"] / info[pid]["mask"])))
            edited[pid] = {
                "target": target, "measured": meas,
                "label": target if hit else meas,
                "label_source": ("target, gaze3d + review" if hit else "gaze3d own")
                                if meas is not None else "target, review only (no gaze3d head box)",
                "face_px": j["labels"][pid]["face_px"],
                "mask": f"masks/{key}/{pid}.png", "input_mask": f"input_masks/{j['scene']}/{pid}.png",
                "off_deg": m.get("vs_label"), "moved_deg": m.get("moved")}
        if edited is None:
            continue
        gt = replay_kept(d, j, okp) if replay else cv2.imread(str(d / "final.png"))
        cv2.imwrite(str(out / "gt" / f"{key}.png"), gt)
        index[key] = {"scene": j["scene"], "category": j.get("category"), "base_view": j["base_view"],
                      "input": f"views/{j['scene']}/{j['base_view']}.png", "gt": f"gt/{key}.png",
                      "size": [gt.shape[1], gt.shape[0]],
                      "reference": {"face_px": j["reference_face_px"], "gaze": target},
                      "edited": edited,
                      "others_unedited": [p for p in j["others"] if p not in edited]}
        if replay:
            index[key]["note"] = (f"made from job {src_key}: {', '.join(missed)} missed the target and "
                                  "were left unedited by re-blending only the kept persons' edits")
        n_people += len(edited)
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8")
    from collections import Counter
    c = Counter(len(x["edited"]) for x in index.values())
    stats = (f"| | |\n|---|---|\n| items | {len(index)} |\n| scenes | {len({x['scene'] for x in index.values()})} |\n"
             f"| edited persons | {n_people} |\n| items by edited count | "
             + ", ".join(f"{k} person{'s' if k > 1 else ''}: {c[k]}" for k in sorted(c)) + " |")
    policy = ("An item in which any edited person missed the target was dropped whole." if args.partial == "drop-job" else
              "Where only some edited persons hit the target, the item was rebuilt with only those "
              "persons edited: their saved edits were re-blended onto the input view, so the others "
              "stay as they were (no pixel paste-back, no seam); see the item's `note`. Items where "
              "nobody hit the target were dropped." if args.partial == "replay" else
              "An edited person who missed the target was kept, labelled with their own gaze3d "
              "direction (`label_source` \"gaze3d own\"), so such an item has more than one target "
              "direction.")
    (out / "README.md").write_text(EXPORT_README.replace("__STATS__", stats).replace("__POLICY__", policy),
                                   encoding="utf-8")
    print(f"[Multi export] {len(index)} item(s), {n_people} edited person(s) -> {out}; "
          f"dropped jobs {len(dropped_jobs)}, undecided persons {len(undecided)}")


def cmd_g3d_pack(store, args):
    """Copy reviewed-OK results (+ their single-person view) for gaze3d on the GPU server."""
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    people = {}
    for d, j, _ in jobs(store, status={"done"}):
        if j.get("review") != "ok":
            continue
        key = f"{j['scene']}__{d.name}"
        after = cv2.imread(str(d / "final.png"))
        before = cv2.imread(j["base_file"])
        assert after.shape == before.shape, key
        cv2.imwrite(str(out / "images" / f"{key}__after.png"), after)
        cv2.imwrite(str(out / "images" / f"{key}__before.png"), before)
        (out / "regions").mkdir(exist_ok=True)
        (out / "person_masks" / j["scene"]).mkdir(parents=True, exist_ok=True)
        for k, pid in enumerate(j["edit"], 1):
            reg = cv2.imread(str(d / f"step{k}_{pid}_region.png"), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(out / "regions" / f"{key}__{pid}.png"), (reg > 0).astype(np.uint8) * 255)
            pm = store.prep / j["scene"] / "persons" / f"{pid}_mask.png"
            cv2.imwrite(str(out / "person_masks" / j["scene"] / f"{pid}.png"), cv2.imread(str(pm)))
        g = j["gaze"]
        people[key] = {"scene": j["scene"], "category": j.get("category"),
                       "base_view": j["base_view"], "size": [after.shape[1], after.shape[0]],
                       "ref_face_px": j["reference_face_px"],
                       "ref_label": [g["dx"], g["dy"], g["dz"]],
                       "ref_yaw_pitch_deg": [g["yaw_deg"], g["pitch_deg"]],
                       "others_in_scene": j["others"],
                       "edit": {pid: {"face_px": j["labels"][pid]["face_px"],
                                      "label_source": "temp"} for pid in j["edit"]},
                       "model": j.get("model")}
    (out / "people.json").write_text(json.dumps(people, indent=1), encoding="utf-8")
    src = Path(__file__).with_name("gaze3d_multi_filter.py")
    (out / src.name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[Multi g3d-pack] {len(people)} job(s), "
          f"{sum(len(p['edit']) for p in people.values())} edited person(s) -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Multi-person gaze edits for the eval set")
    ap.add_argument("--data", default=str(E.PROJECT_ROOT / "eval_dataset"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep-people")
    p.add_argument("--images", nargs="+")
    p.add_argument("--redo", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--release", required=True, help="local copy of the published dataset")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("run")
    p.add_argument("--ids", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--yes", action="store_true")
    p.add_argument("--model", help="Gemini image model id (default: model_utils.GEMINI_MODEL)")
    p = sub.add_parser("verdict")
    p.add_argument("--file", required=True, help='JSON {"ok": [keys], "bad": [keys]}')
    p = sub.add_parser("masks")
    p.add_argument("--redo", action="store_true")
    p = sub.add_parser("export")
    p.add_argument("--verdicts", required=True, help='JSON {"keep": ["<key>--<pid>"], "drop": [...]}')
    p.add_argument("--g3d", required=True, help="gaze3d result JSON (gaze3d_multi_filter.py score)")
    p.add_argument("--out", required=True)
    p.add_argument("--partial", choices=["replay", "drop-job", "own-label"], default="replay",
                   help="item with a missed person: rebuild it with only the kept persons edited, "
                        "drop it, or keep that person with their own gaze3d label")
    p = sub.add_parser("g3d-pack")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    store = E.Store(Path(args.data))
    {"prep-people": cmd_prep_people, "plan": cmd_plan, "run": cmd_run,
     "verdict": cmd_verdict, "masks": cmd_masks, "export": cmd_export, "g3d-pack": cmd_g3d_pack}[args.cmd](store, args)


if __name__ == "__main__":
    main()
