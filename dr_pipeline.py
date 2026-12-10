"""
Retinal Fundus Image Analysis for Diabetic Retinopathy Detection
----------------------------------------------------------------
Classical image-processing pipeline (no deep learning):

  1. Pre-processing   : FOV mask, green channel, CLAHE, shade correction
  2. Vessel segmentation : multi-scale Frangi vesselness + threshold + cleanup
  3. Lesion detection :
        - Exudates (bright)      -> white top-hat
        - Microaneurysms / haemorrhages (dark) -> black-hat minus vessels
  4. Severity indication : rule-based on lesion counts/area (educational only)
  5. Evaluation       : Sensitivity / Specificity / Accuracy / Dice on DRIVE

Usage
-----
  python dr_pipeline.py demo
  python dr_pipeline.py analyze --input path/to/image_or_folder --out results
  python dr_pipeline.py evaluate --images DRIVE/test/images \
         --gt DRIVE/test/1st_manual --masks DRIVE/test/mask --out results_drive

NOT a medical device. For academic use only.
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np
from skimage.filters import frangi
from skimage.morphology import remove_small_objects
from skimage.measure import label, regionprops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# 1. Pre-processing
# --------------------------------------------------------------------------
def resize_keep_aspect(bgr, max_side=512):
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return bgr
    return cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def fov_mask(bgr):
    """Field-of-view mask (the circular retina area), slightly eroded to
    avoid strong edge responses at the border."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    m = (gray > 15).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 1, -1)
    k = max(3, (min(bgr.shape[:2]) // 40) | 1)
    out = cv2.erode(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return out.astype(bool)


def enhance(bgr, mask):
    """Green channel -> CLAHE -> background (shade) correction."""
    green = bgr[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(green)
    k = (min(g.shape) // 10) | 1
    bg = cv2.medianBlur(g, k)
    corr = g.astype(np.float32) - bg.astype(np.float32)
    corr = corr - corr[mask].min() if mask.any() else corr
    corr = cv2.normalize(corr, None, 0, 255, cv2.NORM_MINMAX)
    corr[~mask] = 0
    return g, corr.astype(np.uint8)


# --------------------------------------------------------------------------
# 2. Vessel segmentation
# --------------------------------------------------------------------------
def segment_vessels(enhanced, mask, sigmas=(1.5, 2, 3), min_size=60):
    """Vessels are dark in the green channel -> invert so they become bright
    ridges, then apply multi-scale Frangi vesselness."""
    inv = 255 - enhanced
    f = frangi(inv.astype(np.float32) / 255.0, sigmas=sigmas, black_ridges=False)
    f[~mask] = 0
    f = f / (f[mask].max() + 1e-9)
    # hysteresis-like: percentile threshold on vesselness inside FOV
    thr = np.percentile(f[mask], 88)
    v = f > thr
    v = remove_small_objects(v, max_size=min_size - 1)
    return v & mask, f


# --------------------------------------------------------------------------
# 3. Lesion detection
# --------------------------------------------------------------------------
def optic_disc_mask(bgr, mask):
    """Rough optic disc location = brightest large blob; used so it is not
    reported as an exudate."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = (min(gray.shape) // 8) | 1
    blur = cv2.GaussianBlur(gray, (k, k), 0).astype(np.float32)
    blur[~mask] = 0
    _, _, _, (x, y) = cv2.minMaxLoc(blur)
    r = int(0.09 * max(gray.shape))
    od = np.zeros(gray.shape, np.uint8)
    cv2.circle(od, (x, y), r, 1, -1)
    return od.astype(bool), (x, y, r)


def detect_exudates(green_clahe, mask, od):
    """Bright lesions via white top-hat; keep compact blobs only (vessel
    reflections and the optic-disc edge are elongated and get rejected)."""
    s = max(11, (min(green_clahe.shape) // 20) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    sm = cv2.GaussianBlur(green_clahe, (5, 5), 0)
    th = cv2.morphologyEx(sm, cv2.MORPH_TOPHAT, se)
    od_big = cv2.dilate(od.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    valid = mask & ~od_big
    if not valid.any():
        return np.zeros_like(mask)
    t = max(25, np.percentile(th[valid], 99.0))
    bright = sm > np.percentile(sm[valid], 97)
    cand = (th > t) & valid & bright
    lab = label(cand)
    ex = np.zeros_like(cand)
    for r in regionprops(lab):
        if r.area >= 8 and r.solidity > 0.75 and r.eccentricity < 0.95:
            ex[lab == r.label] = True
    return ex


def detect_dark_lesions(green_clahe, mask, od):
    """Microaneurysms (tiny, round) and haemorrhages (larger compact blobs).
    Vessel fragments are rejected by shape (elongated / low solidity)."""
    s = max(9, (min(green_clahe.shape) // 35) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
    sm = cv2.GaussianBlur(green_clahe, (3, 3), 0)
    bh = cv2.morphologyEx(sm, cv2.MORPH_BLACKHAT, se)
    od_big = cv2.dilate(od.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    valid = mask & ~od_big
    ma = np.zeros_like(mask)
    hem = np.zeros_like(mask)
    if not valid.any():
        return ma, hem
    t = max(20, np.percentile(bh[valid], 98.5))
    dark = (bh > t) & valid
    lab = label(dark)
    for r in regionprops(lab):
        if r.solidity < 0.8 or r.eccentricity > 0.9:
            continue  # elongated -> vessel piece
        circ = 4 * np.pi * r.area / (r.perimeter ** 2 + 1e-9)
        if 4 <= r.area <= 120 and circ > 0.5:
            ma[lab == r.label] = True
    # larger scale for haemorrhages (blobs wider than the MA structuring element)
    s2 = max(31, (min(green_clahe.shape) // 14) | 1)
    se2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s2, s2))
    bh2 = cv2.morphologyEx(cv2.GaussianBlur(green_clahe, (5, 5), 0), cv2.MORPH_BLACKHAT, se2)
    t2 = max(25, np.percentile(bh2[valid], 99.0))
    lab2 = label((bh2 > t2) & valid)
    for r in regionprops(lab2):
        if r.area > 120 and r.solidity > 0.8 and r.eccentricity < 0.85:
            hem[lab2 == r.label] = True
    ma &= ~hem
    return ma, hem


# --------------------------------------------------------------------------
# 4. Severity indication (rule based, educational)
# --------------------------------------------------------------------------
def grade(n_ma, n_hem, n_ex, fov_area):
    ex_pct = 0.0
    score = n_ma + 3 * n_hem + 2 * n_ex
    if score == 0:
        return "No DR signs", 0
    if n_hem == 0 and n_ex == 0 and n_ma <= 5:
        return "Mild (possible)", 1
    if score < 30:
        return "Moderate (possible)", 2
    return "Severe / Proliferative (possible)", 3


# --------------------------------------------------------------------------
# Full pipeline
# --------------------------------------------------------------------------
def process(bgr, max_side=512):
    if max_side:
        bgr = resize_keep_aspect(bgr, max_side)
    mask = fov_mask(bgr)
    g_clahe, enh = enhance(bgr, mask)
    od, od_info = optic_disc_mask(bgr, mask)
    ex = detect_exudates(g_clahe, mask, od)
    ma, hem = detect_dark_lesions(g_clahe, mask, od)
    # Inpaint lesions + optic disc so Frangi does not trace their edges
    blobs = (ex | ma | hem | od).astype(np.uint8)
    blobs = cv2.dilate(blobs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    enh_clean = cv2.inpaint(enh, blobs, 5, cv2.INPAINT_TELEA)
    vessels, vesselness = segment_vessels(enh_clean, mask)
    n_ex = label(ex).max()
    n_ma = label(ma).max()
    n_hem = label(hem).max()
    g_label, g_level = grade(n_ma, n_hem, n_ex, mask.sum())
    return dict(
        bgr=bgr, mask=mask, enhanced=enh, vessels=vessels, optic_disc=od_info,
        exudates=ex, microaneurysms=ma, haemorrhages=hem,
        stats=dict(
            vessel_density_pct=round(100 * vessels.sum() / max(mask.sum(), 1), 2),
            exudate_count=int(n_ex), microaneurysm_count=int(n_ma),
            haemorrhage_count=int(n_hem), grade=g_label, grade_level=int(g_level)),
    )


def overlay(res):
    img = cv2.cvtColor(res["bgr"], cv2.COLOR_BGR2RGB).copy()
    img[res["vessels"]] = (0, 200, 0)
    img[res["exudates"]] = (255, 255, 0)
    img[res["microaneurysms"]] = (0, 120, 255)
    img[res["haemorrhages"]] = (255, 0, 0)
    return img


def save_report(res, out_png, title=""):
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    ax = ax.ravel()
    ax[0].imshow(cv2.cvtColor(res["bgr"], cv2.COLOR_BGR2RGB)); ax[0].set_title("1. Original")
    ax[1].imshow(res["enhanced"], cmap="gray"); ax[1].set_title("2. Enhanced (green + CLAHE + shade corr.)")
    ax[2].imshow(res["vessels"], cmap="gray"); ax[2].set_title("3. Vessel segmentation")
    lesions = np.zeros(res["bgr"].shape, np.uint8)
    lesions[res["exudates"]] = (255, 255, 0)
    lesions[res["microaneurysms"]] = (0, 120, 255)
    lesions[res["haemorrhages"]] = (255, 0, 0)
    ax[3].imshow(lesions); ax[3].set_title("4. Lesions (yellow=exudate, blue=MA, red=haem.)")
    ax[4].imshow(overlay(res)); ax[4].set_title("5. Overlay")
    ax[5].axis("off")
    s = res["stats"]
    ax[5].text(0, 0.9, "\n".join([
        f"{title}", "",
        f"Vessel density : {s['vessel_density_pct']} %",
        f"Exudates       : {s['exudate_count']}",
        f"Microaneurysms : {s['microaneurysm_count']}",
        f"Haemorrhages   : {s['haemorrhage_count']}",
        "", f"Indication: {s['grade']}",
        "", "Educational use only - not a diagnosis."]),
        va="top", family="monospace", fontsize=12)
    for a in ax[:5]:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Evaluation (DRIVE)
# --------------------------------------------------------------------------
def read_gray_any(path):
    from PIL import Image
    return np.array(Image.open(path).convert("L"))


def metrics(pred, gt, region):
    p, g = pred[region], gt[region]
    tp = np.sum(p & g); tn = np.sum(~p & ~g)
    fp = np.sum(p & ~g); fn = np.sum(~p & g)
    return dict(
        sensitivity=tp / (tp + fn + 1e-9),
        specificity=tn / (tn + fp + 1e-9),
        accuracy=(tp + tn) / (tp + tn + fp + fn + 1e-9),
        dice=2 * tp / (2 * tp + fp + fn + 1e-9))


def evaluate(images, gt_dir, mask_dir, out):
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(images, "*")))
    rows = []
    for f in files:
        base = os.path.basename(f).split("_")[0]  # DRIVE: 01_test.tif -> 01
        gts = glob.glob(os.path.join(gt_dir, base + "*"))
        if not gts:
            continue
        bgr = cv2.imread(f)
        if bgr is None:
            from PIL import Image
            bgr = cv2.cvtColor(np.array(Image.open(f).convert("RGB")), cv2.COLOR_RGB2BGR)
        gt = read_gray_any(gts[0]) > 127
        res = process(bgr, max_side=None)  # native resolution
        if mask_dir:
            ms = glob.glob(os.path.join(mask_dir, base + "*"))
            region = read_gray_any(ms[0]) > 127 if ms else res["mask"]
        else:
            region = res["mask"]
        m = metrics(res["vessels"], gt, region)
        m["image"] = os.path.basename(f)
        rows.append(m)
        cv2.imwrite(os.path.join(out, base + "_vessels.png"),
                    (res["vessels"] * 255).astype(np.uint8))
        print(f"{m['image']}: Se={m['sensitivity']:.3f} Sp={m['specificity']:.3f} "
              f"Acc={m['accuracy']:.3f} Dice={m['dice']:.3f}")
    if rows:
        avg = {k: float(np.mean([r[k] for r in rows]))
               for k in ("sensitivity", "specificity", "accuracy", "dice")}
        print("\nAVERAGE:", {k: round(v, 3) for k, v in avg.items()})
        with open(os.path.join(out, "metrics.json"), "w") as fh:
            json.dump(dict(per_image=rows, average=avg), fh, indent=2, default=float)
    else:
        print("No image / ground-truth pairs found. Check folder paths and names.")


# --------------------------------------------------------------------------
# Synthetic demo image (so the project runs without downloading a dataset)
# --------------------------------------------------------------------------
def synthetic_fundus(size=600, seed=1):
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    cv2.circle(img, (c, c), int(size * 0.47), (30, 60, 150), -1)       # BGR retina
    img = cv2.GaussianBlur(img, (0, 0), 25)
    cv2.circle(img, (c, c), int(size * 0.47), (35, 70, 170), -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    od = (int(size * 0.7), c)
    cv2.circle(img, od, int(size * 0.06), (120, 200, 240), -1)         # optic disc
    for _ in range(14):                                                  # vessels
        p = np.array(od, float); ang = rng.uniform(0, 2 * np.pi)
        for _ in range(60):
            ang += rng.normal(0, 0.15)
            q = p + 9 * np.array([np.cos(ang), np.sin(ang)])
            cv2.line(img, tuple(p.astype(int)), tuple(q.astype(int)), (15, 35, 100), 2)
            p = q
    for _ in range(8):                                                   # exudates
        x, y = rng.integers(c - 150, c + 100, 2)
        cv2.circle(img, (int(x), int(y)), int(rng.integers(3, 7)), (140, 235, 245), -1)
    for _ in range(12):                                                  # MAs
        x, y = rng.integers(c - 150, c + 120, 2)
        cv2.circle(img, (int(x), int(y)), 3, (10, 20, 110), -1)
    cv2.circle(img, (c - 60, c + 60), 12, (10, 20, 90), -1)             # haemorrhage
    out = np.zeros_like(img)
    cv2.circle(out, (c, c), int(size * 0.47), (1, 1, 1), -1)
    return img * out


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    a = sub.add_parser("analyze")
    a.add_argument("--input", required=True)
    a.add_argument("--out", default="results")
    e = sub.add_parser("evaluate")
    e.add_argument("--images", required=True)
    e.add_argument("--gt", required=True)
    e.add_argument("--masks", default=None)
    e.add_argument("--out", default="results_drive")
    args = ap.parse_args()

    if args.cmd == "demo":
        os.makedirs("results", exist_ok=True)
        img = synthetic_fundus()
        cv2.imwrite("results/synthetic_input.png", img)
        res = process(img)
        save_report(res, "results/demo_report.png", "Synthetic demo image")
        print(json.dumps(res["stats"], indent=2))
    elif args.cmd == "analyze":
        os.makedirs(args.out, exist_ok=True)
        paths = (sorted(glob.glob(os.path.join(args.input, "*")))
                 if os.path.isdir(args.input) else [args.input])
        summary = {}
        for p in paths:
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            res = process(bgr)
            name = os.path.splitext(os.path.basename(p))[0]
            save_report(res, os.path.join(args.out, name + "_report.png"), name)
            summary[name] = res["stats"]
            print(name, res["stats"])
        with open(os.path.join(args.out, "summary.json"), "w") as fh:
            json.dump(summary, fh, indent=2)
    else:
        evaluate(args.images, args.gt, args.masks, args.out)


if __name__ == "__main__":
    main()
