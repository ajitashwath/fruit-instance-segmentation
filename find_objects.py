#!/usr/bin/env python3
"""
find_objects.py -- find and label fruit instances with classical OpenCV only.

Pipeline: search (background model) -> split (distance transform + watershed)
          -> describe (shape + colour features) -> match (k-means on colour)
          -> label (contours, names, counts).

Usage:
    python find_objects.py photo.jpg
    python find_objects.py photos_folder/          # all images in the folder
    python find_objects.py photo.jpg --out results --no-debug

No training, no pretrained model. One config dict below holds every parameter.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# All tunable parameters in one place. Values are fractions of the image size
# where possible, so the same numbers work on different photo sizes.
# --------------------------------------------------------------------------
CONFIG = {
    # ---- input ----
    "max_width": 960,             # resize to this width for edge-speed (px)
    "min_width": 640,             # do not downscale below this width (px)

    # ---- stage 1: foreground / background model ----
    "border_frac": 0.04,          # border band used to learn the background
    "dist_weights": (0.35, 1.0, 1.0),   # Lab (L, a, b) weights: chroma > lightness
    "dist_percentile": 99.5,      # normalisation point for the distance map
    "otsu_safety": 0.85,          # scale Otsu threshold (lower = more foreground)
    "blur_sigma": 1.0,            # smoothing before thresholding (px)
    "border_clusters": 3,         # border colours: table, plate rim, dark gaps ...
    "border_min_share": 0.08,     # drop a border colour with less than this share
    "bg_seed": 7,
    "shadow_chroma_max": 8.0,     # a pixel darker than the table with |chroma| below
    "shadow_dark_min": 3.0,       # this, and darker than the table by this much, is shadow
    "morph_frac": 0.008,          # open/close kernel = frac * min(H, W)
    "fill_holes": True,           # fill holes made by specular highlights

    # ---- stage 2: splitting touching fruit ----
    "dt_smooth_sigma": 2.0,       # Gaussian sigma on the distance transform
    "marker_frac": 0.12,          # marker disk radius = frac * distance-transform peak
    "peak_min_dist_frac": 0.045,  # floor for peak separation = frac * min(H, W)
    "peak_sep_ratio": 0.55,       # two peaks must be this * (r1 + r2) apart
    "peak_min_value_frac": 0.20,  # ignore peaks thinner than frac * max radius
    "peak_prominence": 0.55,      # drop a peak weaker than this * a near taller peak

    # ---- stage 3: region filters (reject non-fruit blobs) ----
    "min_area_frac": 0.0012,      # region area / image area
    "max_area_frac": 0.25,
    "min_circularity": 0.50,      # 4*pi*A / P^2
    "max_aspect": 2.10,           # long side / short side of min-area rectangle
    "min_solidity": 0.86,         # area / convex hull area

    # ---- stage 4: colour grouping ----
    "k_min": 1,
    "k_max": 4,
    "min_silhouette": 0.35,       # below this, fall back to one colour group
    "kmeans_seed": 7,
    "kmeans_attempts": 10,

    # ---- output ----
    "label_font_scale": 0.5,
    "label_thickness": 1,
    "draw_contour_thickness": 2,
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# I/O helpers (unicode-safe paths on Windows)
# --------------------------------------------------------------------------
def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return img


def imwrite(path, img, quality=95):
    path = Path(path)
    ext = path.suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"cannot encode image: {path}")
    buf.tofile(str(path))


def load_resized(path, cfg):
    """Read an image and scale it down to edge-friendly width."""
    img = imread(path)
    h, w = img.shape[:2]
    long_side = max(h, w)
    target = min(max(cfg["max_width"], cfg["min_width"]), long_side)
    if target < long_side:
        scale = target / long_side
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))),
                         interpolation=cv2.INTER_AREA)
    return img


# --------------------------------------------------------------------------
# Stage 1 -- SEARCH: learn the table colour from the borders, take the
# difference in Lab space, threshold it with Otsu.
# Why: the background is visible on all four edges, so the border band is a
# free sample of "not fruit". Chroma (a, b) gets a higher weight than
# lightness (L), so a soft shadow that only darkens the table still matches
# the table colour, while a fruit that merely has similar brightness does not.
# --------------------------------------------------------------------------
def _border_colours(border_px, cfg):
    """Return the border colours, most common first."""
    n = len(border_px)
    median = np.median(border_px, axis=0).astype(np.float32) if n else np.zeros(3, np.float32)
    k = min(int(cfg["border_clusters"]), max(1, n // 200))
    if k < 2:
        return median[None, :]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    cv2.setRNGSeed(cfg["bg_seed"])
    _, labels, centres = cv2.kmeans(border_px, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    counts = np.bincount(labels.ravel(), minlength=k)
    share = counts / max(1, counts.sum())
    keep = share >= cfg["border_min_share"]
    if not keep.any():
        keep[np.argmax(share)] = True
    order = np.argsort(-np.where(keep, share, -1.0))
    return centres[order][keep[order]].astype(np.float32)


def foreground_mask(bgr, cfg):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    band = max(2, int(round(cfg["border_frac"] * min(h, w))))

    border = np.zeros((h, w), dtype=bool)
    border[:band, :] = True
    border[-band:, :] = True
    border[:, :band] = True
    border[:, -band:] = True

    # One median colour is not enough when the border shows more than the table
    # (a plate rim, a basket weave, a dark gap). A few border colours, each
    # weighted by how much of the border it covers, model all of them.
    border_px = lab[border].astype(np.float32)
    if len(border_px) > 20000:
        border_px = border_px[::2]
    centres = _border_colours(border_px, cfg)
    bg = centres[0]            # most common border colour, used for the report

    wl, wa, wb = cfg["dist_weights"]
    stack = np.empty((len(centres), h, w), np.float32)
    for i, c in enumerate(centres):
        dL = lab[..., 0] - c[0]
        da = lab[..., 1] - c[1]
        db = lab[..., 2] - c[2]
        stack[i] = wl * dL * dL + wa * da * da + wb * db * db
    nearest = np.argmin(stack, axis=0)
    dist = np.sqrt(stack.min(axis=0))

    ref = centres[nearest]           # closest border colour, per pixel
    dL = lab[..., 0] - ref[..., 0]
    da = lab[..., 1] - ref[..., 1]
    db = lab[..., 2] - ref[..., 2]

    top = np.percentile(dist, cfg["dist_percentile"])
    top = top if top > 1e-3 else 1.0
    dist_u8 = np.clip(dist / top * 255.0, 0, 255).astype(np.uint8)

    if cfg["blur_sigma"] > 0:
        dist_u8 = cv2.GaussianBlur(dist_u8, (0, 0), cfg["blur_sigma"])

    otsu_val, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = max(1, int(round(otsu_val * cfg["otsu_safety"])))
    mask = np.where(dist_u8 >= thresh, 255, 0).astype(np.uint8)

    # A shadow is darker than the table but keeps the table's colour. Such a
    # pixel would otherwise glue two touching fruit into one blob, so it is
    # removed even when its lightness difference is large. Compare against the
    # main border colour only: the darker side of a red apple is close to a
    # dark red plate, and a per-pixel nearest colour would eat the fruit.
    dL_bg = lab[..., 0] - bg[0]
    da_bg = lab[..., 1] - bg[1]
    db_bg = lab[..., 2] - bg[2]
    chroma_bg = np.sqrt(da_bg * da_bg + db_bg * db_bg)
    shadow = (dL_bg < -cfg["shadow_dark_min"]) & (chroma_bg < cfg["shadow_chroma_max"])
    mask[shadow] = 0

    k = max(3, int(round(cfg["morph_frac"] * min(h, w))) | 1)  # odd kernel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    if cfg["fill_holes"]:
        # Fill only small holes (glare spots), never the gap between fruit.
        padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        flood = padded.copy()
        ff_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)[1:-1, 1:-1]
        max_hole = 0.002 * h * w
        n, lab_holes, stats, _ = cv2.connectedComponentsWithStats((holes > 0).astype(np.uint8), 8)
        small = np.zeros_like(holes)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] <= max_hole:
                small[lab_holes == i] = 255
        mask = cv2.bitwise_or(mask, small)

    return mask, dist_u8, bg


# --------------------------------------------------------------------------
# Stage 2 -- SPLIT: the distance transform peaks at the centre of every round
# object, so its local maxima are one marker per fruit. We take local maxima
# (not a global size threshold), so a small mandarin and a big grapefruit in
# the same photo both get a marker. Watershed then cuts the shared boundary.
# --------------------------------------------------------------------------
def find_peaks(mask, cfg):
    h, w = mask.shape[:2]
    dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    if cfg["dt_smooth_sigma"] > 0:
        dt_s = cv2.GaussianBlur(dt, (0, 0), cfg["dt_smooth_sigma"])
    else:
        dt_s = dt

    radius = max(3, int(round(cfg["peak_min_dist_frac"] * min(h, w))))
    k = 2 * radius + 1
    local_max = cv2.dilate(dt_s, np.ones((k, k), np.uint8))
    max_val = float(dt_s.max()) if dt_s.size else 0.0
    if max_val < 2.0:            # empty or hairline mask: no instance to split
        return dt, []
    cand = ((dt_s >= local_max - 1e-6) &
            (dt_s >= cfg["peak_min_value_frac"] * max_val)).astype(np.uint8)

    n, comp, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    peaks = []
    for i in range(1, n):
        ys, xs = np.where(comp == i)
        if ys.size == 0:
            continue
        j = int(np.argmax(dt_s[ys, xs]))
        peaks.append((int(ys[j]), int(xs[j]), float(dt_s[ys[j], xs[j]])))

    # Keep one peak per spot, strongest first. Two real fruit are about
    # r1 + r2 apart, so the allowed separation scales with the peak heights
    # (the distance transform value is the object radius). That stops one big
    # apple from being split in two, and still keeps a small fruit that sits
    # next to a big one.
    peaks.sort(key=lambda p: -p[2])
    floor = max(2.0, radius * 0.5)
    kept = []
    for p in peaks:
        ok = True
        for q in kept:
            d = np.hypot(p[0] - q[0], p[1] - q[1])
            if d < max(floor, cfg["peak_sep_ratio"] * (p[2] + q[2])):
                ok = False
                break
        if ok:
            kept.append(p)

    strong = []
    for p in kept:
        suppressed = False
        for q in strong:
            if (p[2] < cfg["peak_prominence"] * q[2] and
                    (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 < (2.5 * radius) ** 2):
                suppressed = True
                break
        if not suppressed:
            strong.append(p)
    return dt, strong


def split_instances(bgr, mask, dt, peaks, cfg):
    """Marker-controlled watershed on the smoothed image.

    Each marker is a small disk, not one pixel: a single-pixel marker loses the
    flood against the background marker, and the fruit body then comes back as
    "background" (this is what happened on real photos).
    """
    h, w = mask.shape[:2]
    fg = mask.astype(bool)
    markers = np.zeros((h, w), np.int32)
    for i, (y, x, v) in enumerate(peaks):
        r = max(2, int(round(v * cfg["marker_frac"])))
        cv2.circle(markers, (x, y), r, i + 2, -1)   # 2..N = objects

    markers[~fg] = 1                            # 1 = background
    # mask pixels still 0 are "unknown" and are decided by the watershed

    surface = cv2.GaussianBlur(bgr, (5, 5), 0)
    ws = cv2.watershed(surface, markers)
    labels = np.where(ws > 1, ws - 1, 0).astype(np.int32)

    # The mask already says "this is fruit". The watershed only decides which
    # instance a fruit pixel belongs to, so a mask pixel must never end up as
    # background. Push the remaining ones out from the nearest label.
    unset = (labels == 0) & fg
    if unset.any():
        ys, xs = np.nonzero(unset)          # work on a crop, not the full image
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = labels[y0:y1, x0:x1]
        sub_fg = fg[y0:y1, x0:x1]
        sub_unset = (sub == 0) & sub_fg
        lab_f = sub.astype(np.float32)
        for _ in range(24):
            if not sub_unset.any():
                break
            grown = cv2.dilate(lab_f, np.ones((3, 3), np.uint8))
            take = sub_unset & (grown > 0)
            sub[take] = grown[take].astype(np.int32)
            lab_f[take] = sub[take]
            sub_unset = (sub == 0) & sub_fg
        labels[y0:y1, x0:x1] = sub
    labels[~fg] = 0

    # Re-index so labels are 1..M, and drop specks (one pass, not one per label).
    uniq, inv = np.unique(labels, return_inverse=True)
    counts = np.bincount(inv.ravel(), minlength=len(uniq))
    remap = np.zeros(len(uniq), np.int32)
    next_id = 1
    for i, old in enumerate(uniq):
        if old == 0 or counts[i] < 4:
            continue
        remap[i] = next_id
        next_id += 1
    return remap[inv].reshape(labels.shape)


def markers_image(bgr, mask, peaks):
    vis = bgr.copy()
    vis = cv2.addWeighted(vis, 0.55, np.dstack([mask] * 3), 0.45, 0)
    for (y, x, v) in peaks:
        cv2.circle(vis, (x, y), max(3, int(v * 0.5)), (0, 0, 255), 2)
        cv2.circle(vis, (x, y), 1, (255, 255, 255), -1)
    cv2.putText(vis, f"peak markers: {len(peaks)}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, f"peak markers: {len(peaks)}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


# --------------------------------------------------------------------------
# Stage 3 -- DESCRIBE: one feature dict per region.
# Colour is measured on the region's own pixels, shape on its contour.
# --------------------------------------------------------------------------
def circular_mean_hue(hues, weights=None):
    """Mean of angles; a plain mean breaks when red sits at hue 0 and 179."""
    if len(hues) == 0:
        return 0.0
    ang = hues.astype(np.float64) * (np.pi / 90.0)  # OpenCV hue: 0..179 -> 0..2pi
    if weights is None:
        c, s = np.cos(ang).mean(), np.sin(ang).mean()
    else:
        wsum = float(weights.sum()) or 1.0
        c, s = (np.cos(ang) * weights).sum() / wsum, (np.sin(ang) * weights).sum() / wsum
    h = np.arctan2(s, c) * (90.0 / np.pi)
    return float(h % 180.0)


def describe_regions(labels, lab, hsv, cfg):
    h, w = labels.shape[:2]
    img_area = float(h * w)
    feats = []
    for rid in np.unique(labels):
        if rid == 0:
            continue
        region = (labels == rid).astype(np.uint8)
        area = int(region.sum())
        if area == 0:
            continue
        # Work on the region's bounding box only: contours on the full image
        # once per region is the slowest part of the pipeline otherwise.
        ys, xs = np.nonzero(region)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        sub = region[y0:y1, x0:x1]
        cnts, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        cnt = cnt + np.array([[x0, y0]], dtype=cnt.dtype)
        perim = cv2.arcLength(cnt, True)
        circ = 4.0 * np.pi * cv2.contourArea(cnt) / (perim * perim) if perim > 0 else 0.0

        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        short, long = min(rw, rh), max(rw, rh)
        aspect = long / short if short > 1e-6 else 99.0

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = cv2.contourArea(cnt) / hull_area if hull_area > 1e-6 else 0.0

        m = sub.astype(bool)
        mean_lab = lab[y0:y1, x0:x1][m].mean(axis=0)
        hues = hsv[y0:y1, x0:x1, 0][m]
        sat = hsv[y0:y1, x0:x1, 1][m]
        feats.append({
            "id": int(rid),
            "area": area,
            "area_frac": area / img_area,
            "circularity": float(circ),
            "aspect": float(aspect),
            "solidity": float(solidity),
            "L": float(mean_lab[0]),
            "a": float(mean_lab[1]),
            "b": float(mean_lab[2]),
            "hue": circular_mean_hue(hues),
            "sat": float(np.mean(sat)),
            "centroid": (float(xs.mean()), float(ys.mean())),
            "contour": cnt,
        })

    for f in feats:
        f["keep"] = (cfg["min_area_frac"] <= f["area_frac"] <= cfg["max_area_frac"]
                     and f["circularity"] >= cfg["min_circularity"]
                     and f["aspect"] <= cfg["max_aspect"]
                     and f["solidity"] >= cfg["min_solidity"])
    return feats


def print_feature_table(feats):
    print("  id  area%   circ  aspect  solid    L     a     b   hue  keep")
    for f in sorted(feats, key=lambda r: -r["area"]):
        print("  {id:>2}  {af:>5.2f}  {ci:>5.2f}  {as_:>5.2f}  {so:>5.2f}"
              "  {L:>4.0f}  {a:>5.1f}  {b:>5.1f}  {hu:>4.0f}  {keep}".format(
                  id=f["id"], af=f["area_frac"] * 100, ci=f["circularity"],
                  as_=f["aspect"], so=f["solidity"], L=f["L"], a=f["a"],
                  b=f["b"], hu=f["hue"], keep="yes" if f["keep"] else "NO"))


# --------------------------------------------------------------------------
# Stage 4 -- MATCH: group the accepted regions by colour. k is not guessed by
# hand: try 1..k_max and keep the k with the best silhouette score. There are
# no class names in the clustering; naming happens afterwards from the hue.
# --------------------------------------------------------------------------
def silhouette(X, labels):
    n = len(X)
    uniq = np.unique(labels)
    if len(uniq) < 2 or n <= len(uniq):
        return -1.0
    diff = X[:, None, :] - X[None, :, :]
    D = np.sqrt((diff ** 2).sum(axis=2))
    np.fill_diagonal(D, 0.0)
    s = np.zeros(n)
    for i in range(n):
        same = labels == labels[i]
        own = same.copy()
        own[i] = False
        if own.sum() == 0:
            s[i] = 0.0
            continue
        a = D[i, own].mean()
        b = min(D[i, labels == u].mean() for u in uniq if u != labels[i])
        denom = max(a, b)
        s[i] = 0.0 if denom <= 1e-9 else (b - a) / denom
    return float(s.mean())


def group_by_colour(feats, cfg):
    """Return (cluster index per feature, k, silhouette) after choosing k."""
    X = np.array([[f["a"], f["b"]] for f in feats], dtype=np.float32)
    n = len(X)
    if n == 0:
        return [], 0, -1.0
    if n < 3:
        return [0] * n, 1, -1.0

    Xn = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    Xn = Xn.astype(np.float32)

    best_k, best_s, best_labels = 1, -1.0, np.zeros(n, np.int32)
    for k in range(max(2, cfg["k_min"]), cfg["k_max"] + 1):
        if k > n:
            break
        cv2.setRNGSeed(cfg["kmeans_seed"] + k)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        _, lab_k, _ = cv2.kmeans(Xn, k, None, criteria,
                                 cfg["kmeans_attempts"], cv2.KMEANS_PP_CENTERS)
        lab_k = lab_k.ravel()
        if len(np.unique(lab_k)) < 2:
            continue
        sc = silhouette(Xn, lab_k)
        if sc > best_s:
            best_k, best_s, best_labels = k, sc, lab_k

    if best_s < cfg["min_silhouette"]:
        return [0] * n, 1, best_s
    return [int(v) for v in best_labels], best_k, best_s


def name_from_hue(hue):
    """Small, transparent rule that turns a hue angle into a word.
    It is not used for matching -- only for the text on the image."""
    h = hue % 180.0
    if h < 8 or h >= 160:
        return "red"
    if h < 22:
        return "orange"
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 140:
        return "teal"
    return "blue-purple"


# --------------------------------------------------------------------------
# Stage 5 -- LABEL: draw contours, "name #n" and per-class counts.
# --------------------------------------------------------------------------
def draw_result(bgr, feats, names, counts):
    vis = bgr.copy()
    for f in feats:
        cx, cy = int(f["centroid"][0]), int(f["centroid"][1])
        cv2.drawContours(vis, [f["contour"]], -1, (0, 255, 0), CONFIG["draw_contour_thickness"])
        text = names[int(f["id"])]
        cv2.circle(vis, (cx, cy), 2, (0, 255, 0), -1)
        cv2.putText(vis, text, (cx - 30, cy + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    CONFIG["label_font_scale"], (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, text, (cx - 30, cy + 5), cv2.FONT_HERSHEY_SIMPLEX,
                    CONFIG["label_font_scale"], (255, 255, 255), 1, cv2.LINE_AA)

    line = "  ".join(f"{n}: {c}" for n, c in counts.items()) or "no objects"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(vis, line, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return vis


# --------------------------------------------------------------------------
# One image through the whole pipeline
# --------------------------------------------------------------------------
def process_image(path, out_dir, cfg, debug=True):
    t0 = time.perf_counter()
    bgr = load_resized(path, cfg)
    name = Path(path).stem

    mask, dist_u8, bg = foreground_mask(bgr, cfg)
    dt, peaks = find_peaks(mask, cfg)
    labels = split_instances(bgr, mask, dt, peaks, cfg)

    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    feats = describe_regions(labels, lab, hsv, cfg)

    kept = [f for f in feats if f["keep"]]
    classes, k, sil = group_by_colour(kept, cfg)

    # Cluster -> word, then number instances inside each word. Two clusters can
    # share a word, so the numbering is per word, not per cluster.
    cluster_hue = {}
    for c in set(classes):
        hs = [f["hue"] for f, cc in zip(kept, classes) if cc == c]
        cluster_hue[c] = circular_mean_hue(np.array(hs))
    cluster_word = {c: name_from_hue(h) for c, h in cluster_hue.items()}

    names, counts, per_word = {}, {}, {}
    for f, c in zip(kept, classes):
        word = cluster_word[c]
        per_word[word] = per_word.get(word, 0) + 1
        names[f["id"]] = f"{word} #{per_word[word]}"
        counts[word] = counts.get(word, 0) + 1

    vis = draw_result(bgr, kept, names, counts)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / f"{name}_final.jpg"
    imwrite(final_path, vis)

    if debug:
        dbg = out_dir / f"{name}_debug"
        dbg.mkdir(parents=True, exist_ok=True)
        imwrite(dbg / "01_mask.png", mask)
        imwrite(dbg / "01_dist.png", dist_u8)
        imwrite(dbg / "02_markers.png", markers_image(bgr, mask, peaks))
        imwrite(dbg / "03_final.jpg", vis)

    print(f"\n== {Path(path).name} ==")
    print(f"  size: {bgr.shape[1]}x{bgr.shape[0]}  border bg Lab: "
          f"L={bg[0]:.0f} a={bg[1]:.1f} b={bg[2]:.1f}")
    print(f"  foreground pixels: {int((mask > 0).sum())}  peaks: {len(peaks)}"
          f"  regions: {len(feats)}  kept: {len(kept)}")
    print_feature_table(feats)
    print(f"  colour groups: k={k}  silhouette={sil:.2f}")
    print("  counts: " + (", ".join(f"{n}={c}" for n, c in sorted(counts.items())) or "none"))
    print(f"  runtime: {elapsed_ms:.0f} ms   ->  {final_path}")

    return {"image": Path(path).name, "counts": counts, "kept": len(kept),
            "k": k, "runtime_ms": round(elapsed_ms, 1), "out": str(final_path)}


def collect_images(target):
    p = Path(target)
    if p.is_dir():
        return sorted(x for x in p.iterdir() if x.suffix.lower() in IMAGE_EXTS)
    if p.is_file():
        return [p]
    raise SystemExit(f"no such file or folder: {target}")


def write_summary(records, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "summary.csv"
    names = sorted({n for r in records for n in r["counts"]})
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image"] + names + ["total_objects", "regions_kept",
                                        "colour_groups", "runtime_ms"])
        for r in records:
            total = sum(r["counts"].values())
            w.writerow([r["image"]] + [r["counts"].get(n, 0) for n in names] +
                       [total, r["kept"], r["k"], r["runtime_ms"]])
    print(f"\nSummary CSV: {csv_path}")


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Find and label fruit instances using classical OpenCV only.")
    ap.add_argument("input", help="image file or folder of images")
    ap.add_argument("--out", default="out", help="output folder (default: out)")
    ap.add_argument("--no-debug", action="store_true", help="skip 01/02/03 debug images")
    args = ap.parse_args(argv)

    images = collect_images(args.input)
    if not images:
        raise SystemExit("no images found")

    records = []
    for img in images:
        try:
            records.append(process_image(img, args.out, CONFIG, debug=not args.no_debug))
        except Exception as exc:  # keep a folder run going past one bad file
            print(f"  !! {img}: {exc}")
    write_summary(records, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
