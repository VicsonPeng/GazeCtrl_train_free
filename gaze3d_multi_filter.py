"""
Measure multi-person edits with gaze3d (idiap/gaze3d) and decide, per edited
person, whether they now look in the reference person's direction.

Runs on the GPU server inside the gaze3d repo's conda env (gazeCVPR). Only
stdlib + numpy + pandas; gaze3d itself is called through its own demo.py.

    # 1) run gaze3d on every image of the package (detects all heads)
    python gaze3d_multi_filter.py run   --pkg g3d_multi --gaze3d ~/gaze3d --device cuda
    # 2) match heads to persons, compute angles, write g3d_multi/result.json
    python gaze3d_multi_filter.py score --pkg g3d_multi --thresh 20
    # 3) ON HOLD: undo the edit on persons that failed, write final/<key>.png + final/index.json
    python gaze3d_multi_filter.py apply --pkg g3d_multi [--override override.json]

Package layout (made by multi_person.py g3d-pack):
    people.json                 one entry per job (see g3d-pack)
    images/<key>__after.png     multi-person result
    images/<key>__before.png    single-person view it was made from
    regions/<key>__<pid>.png    pixels the edit of <pid> was allowed to change
                                (regions of one job never overlap)

gaze3d output is a unit vector in the Gaze360 head frame (x left, y up, z from
camera to head). It is turned into camera coordinates with a pinhole guess
(only with --focal; default is a plain axis flip) and then into this dataset's
convention: dx > 0 right, dy > 0 up, dz > 0 toward the camera.
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd


def head_to_ours(g, box, W, H, f=None):
    """Gaze360 head-frame vector -> dataset convention.

    Default (f None): plain axis flip, as for a head at the image centre - the
    same reading as the per-view labels. With f given, the head-frame is first
    rotated into camera coordinates (gaze3d README) using a pinhole guess.
    """
    if not f:
        g = np.asarray(g, float)
        return np.array([-g[0], g[1], -g[2]]) / np.linalg.norm(g)
    u = 0.5 * (box[0] + box[2])
    v = 0.5 * (box[1] + box[3])
    z = np.array([(u - W / 2) / f, (v - H / 2) / f, 1.0])
    z /= np.linalg.norm(z)
    a = np.array([0.0, -1.0, 0.0])
    y = a - a.dot(z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    gx, gy, gz = g
    c = x * gx + y * gy + z * gz           # OpenCV camera: x right, y down, z forward
    c = c / np.linalg.norm(c)
    return np.array([c[0], -c[1], -c[2]])  # dx right, dy up, dz toward camera


def ang(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    d = a.dot(b) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, d))))


def yaw_pitch(g):
    return (round(math.degrees(math.atan2(g[0], g[2])), 1),
            round(math.degrees(math.asin(max(-1, min(1, g[1])))), 1))


def cmd_run(a):
    img_dir = os.path.join(a.pkg, "images")
    out_dir = os.path.abspath(os.path.join(a.pkg, "g3d_out"))
    os.makedirs(out_dir, exist_ok=True)
    demo = os.path.join(os.path.expanduser(a.gaze3d), "demo.py")
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.png")))
    for i, p in enumerate(imgs):
        stem = os.path.splitext(os.path.basename(p))[0]
        if glob.glob(os.path.join(out_dir, stem + "*predicted_gaze.csv")) and not a.force:
            continue
        print(f"[{i+1}/{len(imgs)}] {stem}", flush=True)
        cmd = [sys.executable, demo, "--input-filename", os.path.abspath(p),
               "--output-dir", out_dir, "--modality", "image", "--device", a.device]
        if a.ckpt:
            cmd += ["--ckpt-path", a.ckpt]
        r = subprocess.run(cmd, cwd=os.path.dirname(demo))
        if r.returncode:
            print(f"  failed ({r.returncode})", flush=True)


def load_heads(out_dir, stem):
    """Return list of (box[4], gaze_head[3]) from gaze3d's CSVs for one image."""
    g = glob.glob(os.path.join(out_dir, stem + "*predicted_gaze.csv"))
    if not g:
        return None
    df = pd.read_csv(g[0])
    cols = {c.lower(): c for c in df.columns}
    need = ["xmin", "ymin", "xmax", "ymax", "gaze_x", "gaze_y", "gaze_z"]
    if not all(k in cols for k in need):
        # boxes may live only in the detection CSV; join on pid
        d = glob.glob(os.path.join(out_dir, stem + "*detected_head.csv"))
        det = pd.read_csv(d[0])
        key = "pid" if "pid" in df.columns and "pid" in det.columns else None
        if key is None:
            raise SystemExit(f"cannot read gaze3d CSV columns: {list(df.columns)}")
        df = df.merge(det, on=[c for c in ("pid", "frame_id") if c in df.columns and c in det.columns],
                      suffixes=("", "_det"))
        cols = {c.lower(): c for c in df.columns}
    heads = []
    for _, r in df.iterrows():
        box = [float(r[cols[k]]) for k in ("xmin", "ymin", "xmax", "ymax")]
        gz = [float(r[cols[k]]) for k in ("gaze_x", "gaze_y", "gaze_z")]
        heads.append((box, gz))
    return heads


def match(heads, face_px):
    """Head box for a face point: smallest box containing it, else nearest centre."""
    x, y = face_px
    inside = [h for h in heads if h[0][0] <= x <= h[0][2] and h[0][1] <= y <= h[0][3]]
    if inside:
        return min(inside, key=lambda h: (h[0][2] - h[0][0]) * (h[0][3] - h[0][1])), 0.0
    best, bd = None, 1e9
    for h in heads:
        cx = 0.5 * (h[0][0] + h[0][2]); cy = 0.5 * (h[0][1] + h[0][3])
        s = max(h[0][2] - h[0][0], h[0][3] - h[0][1])
        d = math.hypot(cx - x, cy - y) / s
        if d < bd:
            best, bd = h, d
    return (best, bd) if bd < 1.0 else (None, bd)


def cmd_score(a):
    people = json.load(open(os.path.join(a.pkg, "people.json")))
    out_dir = os.path.join(a.pkg, "g3d_out")
    res = {}
    n_ok = n_all = 0
    for key, job in people.items():
        W, H = job["size"]
        r = {"persons": {}}
        meas = {}
        for which in ("before", "after"):
            heads = load_heads(out_dir, f"{key}__{which}")
            if heads is None:
                r["error"] = f"no gaze3d output for {which}"
                continue
            meas[which] = {}
            for pid, fp in [("ref", job["ref_face_px"])] + [(p, v["face_px"]) for p, v in job["edit"].items()]:
                h, d = match(heads, fp)
                if h is None:
                    meas[which][pid] = None
                    continue
                g = head_to_ours(h[1], h[0], W, H, a.focal)
                meas[which][pid] = {"gaze": [round(float(v), 4) for v in g],
                                    "yaw_pitch": yaw_pitch(g), "box": [round(v) for v in h[0]],
                                    "match_dist": round(d, 2)}
        label = job["ref_label"]
        ref_after = (meas.get("after") or {}).get("ref")
        r["ref"] = {"label": label, "label_yaw_pitch": yaw_pitch(label),
                    "after": ref_after, "before": (meas.get("before") or {}).get("ref")}
        if ref_after:
            r["ref"]["err_vs_label"] = round(ang(ref_after["gaze"], label), 1)
        for pid in job["edit"]:
            m_after = (meas.get("after") or {}).get(pid)
            m_before = (meas.get("before") or {}).get(pid)
            p = {"after": m_after, "before": m_before}
            if m_after:
                p["vs_label"] = round(ang(m_after["gaze"], label), 1)
                if ref_after:
                    p["vs_ref_measured"] = round(ang(m_after["gaze"], ref_after["gaze"]), 1)
                if m_before:
                    p["moved"] = round(ang(m_after["gaze"], m_before["gaze"]), 1)
                if m_before:
                    p["before_vs_label"] = round(ang(m_before["gaze"], label), 1)
                p["pass"] = p["vs_label"] <= a.thresh
            else:
                p["pass"] = None   # head not found: decide by eye
            n_all += 1
            n_ok += bool(p["pass"])
            r["persons"][pid] = p
        res[key] = r
    out = os.path.join(a.pkg, "result.json")
    json.dump({"thresh_deg": a.thresh, "focal": a.focal, "jobs": res}, open(out, "w"), indent=1)
    print(f"{n_ok}/{n_all} edited persons within {a.thresh} deg of the reference label -> {out}")


def cmd_apply(a):
    """Keep passing persons; paste the before-pixels back over every failed one.

    ON HOLD: the pasted region may leave a visible seam; not for release data yet.
    """
    print("WARNING: apply is on hold (paste-back may leave artifacts); output is for inspection only.")
    from PIL import Image
    people = json.load(open(os.path.join(a.pkg, "people.json")))
    res = json.load(open(os.path.join(a.pkg, "result.json")))["jobs"]
    ovr = json.load(open(a.override)) if a.override else {}
    out_dir = os.path.join(a.pkg, "final")
    os.makedirs(out_dir, exist_ok=True)
    index, undecided = {}, []
    for key, job in people.items():
        verdict = {}
        for pid in job["edit"]:
            v = ovr.get(key, {}).get(pid, res.get(key, {}).get("persons", {}).get(pid, {}).get("pass"))
            if v is None:
                undecided.append(f"{key}:{pid}")
            verdict[pid] = bool(v)
        kept = [p for p, v in verdict.items() if v]
        if not kept:
            continue
        after = np.array(Image.open(os.path.join(a.pkg, "images", f"{key}__after.png")).convert("RGB"))
        before = np.array(Image.open(os.path.join(a.pkg, "images", f"{key}__before.png")).convert("RGB"))
        out = after.copy()
        for pid, ok in verdict.items():
            if not ok:
                reg = np.array(Image.open(os.path.join(a.pkg, "regions", f"{key}__{pid}.png")).convert("L")) > 0
                out[reg] = before[reg]
        Image.fromarray(out).save(os.path.join(out_dir, f"{key}.png"))
        index[key] = {"edited": kept, "dropped": [p for p, v in verdict.items() if not v],
                      "target_gaze": job["ref_label"], "face_px": {p: job["edit"][p]["face_px"] for p in kept}}
    json.dump(index, open(os.path.join(out_dir, "index.json"), "w"), indent=1)
    print(f"{len(index)} job(s) kept, {sum(len(v['edited']) for v in index.values())} edited person(s) -> {out_dir}")
    if undecided:
        print(f"{len(undecided)} person(s) with no gaze3d match were DROPPED; decide them in --override: {undecided}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--pkg", required=True)
    r.add_argument("--gaze3d", required=True, help="path to the cloned idiap/gaze3d repo")
    r.add_argument("--device", default="cuda")
    r.add_argument("--ckpt", default=None)
    r.add_argument("--force", action="store_true")
    s = sp.add_parser("score")
    s.add_argument("--pkg", required=True)
    s.add_argument("--thresh", type=float, default=20.0)
    s.add_argument("--focal", type=float, default=None, help="focal in px for the perspective correction (default: none, plain axis flip)")
    p = sp.add_parser("apply")
    p.add_argument("--pkg", required=True)
    p.add_argument("--override", help='JSON {"<key>": {"<pid>": true|false}} to overrule pass')
    a = ap.parse_args()
    {"run": cmd_run, "score": cmd_score, "apply": cmd_apply}[a.cmd](a)


if __name__ == "__main__":
    main()
