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
    p = sub.add_parser("g3d-pack")
    p.add_argument("--out", required=True)
    args = ap.parse_args()
    store = E.Store(Path(args.data))
    {"prep-people": cmd_prep_people, "plan": cmd_plan, "run": cmd_run,
     "verdict": cmd_verdict, "g3d-pack": cmd_g3d_pack}[args.cmd](store, args)


if __name__ == "__main__":
    main()
