import os
import json
import random
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple, List

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_util

from fonts import font_files
from pen_colors import pen_colors
# ----------------------------
# Config / Hyperparameters
# ----------------------------

import os
import json
import random
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple, List

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as mask_util

from fonts import font_files
from pen_colors import pen_colors
# ----------------------------
# Config / Hyperparameters
# ----------------------------

DEFAULT_CFG: Dict[str, Any] = {
    "io": {
        # Maximum width/height for the generated image.
        # The input background + mask are resized so that max(w,h) <= max_dim.
        # Smaller => faster + smaller text area; larger => more detail + slower.
        "max_dim": 1024,
    },

    "mask": {
        # Morphological close kernel size (ellipse).
        # Fills small holes/gaps inside the mask to create more continuous writing regions.
        # Increase if the mask is fragmented; too high can overfill and allow writing outside intended area.
        "close_ks": 9,

        # Morphological dilate kernel size (ellipse).
        # Expands the mask slightly outward to provide buffer room and avoid edge clipping.
        # Increase if you frequently fail mask checks near edges; too high can spill into forbidden regions.
        "dilate_ks": 7,

        # distanceTransform internal mask size (OpenCV): typically 3 or 5.
        # 5 is smoother/more accurate but slightly slower.
        "dist_l2_mask_size": 5,
    },

    "rotation": {
        # Master toggle for rotation-aware placement + rotating the final ink layer.
        "enabled": True,

        # If abs(estimated_angle) <= min_apply_deg, skip rotating the layer.
        # Helps avoid tiny rotations that add blur without benefit.
        "min_apply_deg": 0.5,

        # "local": estimate orientation from the mask region using minAreaRect
        # "none": disable rotation entirely (treat everything axis-aligned)
        "mode": "local",
    },

    "passes": [
        # Placement uses multiple passes from strict => relaxed => forced.
        # Each pass defines how far inside bbox we try, and how strict mask safety is.

        # margin: inset from bbox border before attempting to write.
        # min_dist: minimum distance (pixels) inside writable mask required at sampled points.
        # min_ratio: fraction of sampled points that must satisfy min_dist.
        # font_scale: multiplies computed font size (smaller text fits easier).

        {"margin": 15, "min_dist": 1.5, "min_ratio": 0.85, "font_scale": 0.90},
        {"margin": 10, "min_dist": 1.0, "min_ratio": 0.75, "font_scale": 0.80},

        # Forced pass: does NOT enforce mask constraints (min_ratio=0 and min_dist=0).
        # This makes sure you still write something even if the mask is tiny/degenerate.
        {"margin": 5,  "min_dist": 0.0, "min_ratio": 0.00, "font_scale": 0.75},
    ],

    "layout": {
        # Desired number of lines to fit in the writable region (rough heuristic).
        # Higher => smaller font; lower => bigger font (may overflow sooner).
        "target_lines": 5,

        # Multiplier for computed line height (ascent+descent).
        # Larger => more vertical spacing, reduces collisions but fits fewer lines.
        "line_height_mult": 1.25,

        # Random baseline jitter per line in pixels: (min,max).
        # Adds handwriting “naturalness”. Too large can cause overlap/overflow.
        "baseline_jitter": (-1.0, 1.0),

        # If True, wrap to next line when current word would exceed right bound.
        # If False, words may be skipped sooner due to overflow.
        "wrap": True,

        # If True, stop writing when reaching the bottom of region.
        # If False, code may continue trying and failing mask checks beyond region.
        "stop_when_out": True,
    },

    "spacing": {
        # The base space advance between words is measured by draw.textlength(" ").
        # This multiplier scales that default spacing.
        # >1.0 increases word gaps; <1.0 packs words tighter.
        "default_space_scale": 1.0,

        # Additional random additive spacing (pixels) applied after each word.
        # Helps simulate variability in handwriting spacing.
        # Too wide can create sparse lines; too negative can cause collisions.
        "additional_space_px": (-0.5, 0.5),
    },

    "noise": {
        # Random vertical wobble per word in pixels.
        # Adds handwriting irregularity. Too high => messy / out-of-bounds.
        "y_wobble": (-2.0, 2.0),

        # Random horizontal shift per word in pixels.
        # Simulates inconsistent pen start positions.
        "x_shift": (-1.0, 1.0),

        # Adds drift proportional to word index: word_idx * uniform(range).
        # Simulates slanted baselines / fatigue. Too high => diagonal lines.
        "line_drift_per_word": (-0.30, 0.30),

        # Per-word font size jitter in pixels (int or (lo,hi)).
        # Example: 2 means +/-2 px around base font_size.
        # Use small values (1-3) to avoid layout mismatch.
        "font_size_jitter_px": 2,
    },

    "font": {
        # Minimum allowed font size after scaling/jitter.
        # If too small, text becomes unreadable; if too large, many words won't fit.
        "min_size": 4,

        # Maximum allowed font size after scaling/jitter.
        "max_size": 40,
    },

    "ink": {
        # Opacity range (alpha) for the handwriting ink (RGBA).
        # Lower => more faint/erasable; higher => bold.
        "opacity": (235, 255),
    },

    "bbox": {
        # When extracting bbox from alpha channel, pixels with alpha > alpha_thresh count as ink.
        # Raise if you get noisy bbox; lower if thin strokes disappear.
        "alpha_thresh": 8,

        # Padding (pixels) added around extracted bbox.
        # Helps include anti-aliased edges and slightly rotated strokes.
        "pad": 2,
    },

    "augment": {
        # Enable insertion of fake words (typos/extra words) into the text stream.
        "enabled": True,

        # Probability of inserting one fake word before each real word.
        # E.g., 0.10 => about 10% of words get a fake predecessor (capped by max_inserts_per_line).
        "insert_prob": 0.10,

        # Cap fake insertions per line to keep it realistic and prevent too many strikes.
        "max_inserts_per_line": 2,

        # Optional list of fake words to sample from.
        # If None, the code generates random alphabetic strings with min_len..max_len.
        "fake_words": None,

        # Fake word length range used when fake_words is None.
        "min_len": 3,
        "max_len": 9,
    },

    "strike": {
        # Enable strikethrough rendering.
        "enabled": True,

        # If True, only strikethrough fake injected words.
        # If False, can strike any words (useful for “edits” in real text too).
        "only_on_fake": True,

        # Random style selection weights. Higher weight => chosen more often.
        # single: one clean line; double: two parallel lines; dense: multiple lines; scribble: wavy stroke.
        "style_weights": {
            "single": 0.45,
            "double": 0.20,
            "dense": 0.20,
            "scribble": 0.15,
        },

        # Vertical location of strike line relative to word bbox height.
        # (0.0=top, 1.0=bottom). Typical strike is around midline.
        "y_rel": (0.45, 0.65),

        # Stroke thickness range (pixels). Higher => heavier pen / marker.
        "thickness": (1, 3),

        # Opacity range (alpha) for strikethrough strokes.
        # Often slightly lower than ink so it looks like a correction.
        "opacity": (140, 230),

        # Small random vertical jitter added to strike y-position in pixels.
        "jitter_px": (-1.5, 1.5),

        # Dense style: draws multiple roughly horizontal strokes (increases “density”).
        # strokes: number of strokes; x_jitter: crops endpoints for messiness.
        "dense": {"strokes": (3, 7), "x_jitter": (0.0, 1.5)},

        # Double style: draws two parallel strokes separated by a small gap.
        "double": {"gap_px": (1.0, 3.0)},

        # Scribble style: draws a polyline with sine-like variation.
        # points: number of polyline points; amp_rel: amplitude relative to bbox height.
        "scribble": {"points": (5, 10), "amp_rel": (0.06, 0.18)},
    }
}



def weighted_choice(weight_map: Dict[str, float]) -> str:
    items = list(weight_map.items())
    labels = [k for k, _ in items]
    weights = [float(w) for _, w in items]
    return random.choices(labels, weights=weights, k=1)[0]


def gen_fake_word(cfg_augment: Dict[str, Any]) -> str:
    # If user provides a vocabulary list, prefer it.
    vocab = cfg_augment.get("fake_words")
    if vocab:
        return random.choice(vocab)

    # Otherwise generate a plausible "word"
    letters = "abcdefghijklmnopqrstuvwxyz"
    L = random.randint(int(cfg_augment["min_len"]), int(cfg_augment["max_len"]))
    w = "".join(random.choice(letters) for _ in range(L))
    # occasional capitalization like a note mistake
    if random.random() < 0.15:
        w = w.capitalize()
    return w


def augment_words(words: List[str], cfg_augment: Dict[str, Any]) -> List[Tuple[str, bool]]:
    """
    Return tokens: (word, is_fake)
    Inserts fake words before some real words.
    """
    out: List[Tuple[str, bool]] = []
    inserts = 0
    max_ins = int(cfg_augment["max_inserts_per_line"])

    for w in words:
        if cfg_augment["enabled"] and inserts < max_ins and random.random() < float(cfg_augment["insert_prob"]):
            out.append((gen_fake_word(cfg_augment), True))
            inserts += 1
        out.append((w, False))

    # Occasionally append an extra fake word at the end
    if cfg_augment["enabled"] and inserts < max_ins and random.random() < (float(cfg_augment["insert_prob"]) * 0.5):
        out.append((gen_fake_word(cfg_augment), True))

    return out


def draw_strikethrough(
    draw: ImageDraw.ImageDraw,
    bbox_xyxy: Tuple[float, float, float, float],
    color_rgba: Tuple[int, int, int, int],
    cfg_strike: Dict[str, Any],
):
    """
    Draws strikethrough within bbox using different styles/densities.
    bbox_xyxy is (x0,y0,x1,y1)
    """
    x0, y0, x1, y1 = bbox_xyxy
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)

    style = weighted_choice(cfg_strike["style_weights"])

    y_rel_lo, y_rel_hi = cfg_strike["y_rel"]
    base_y = y0 + random.uniform(float(y_rel_lo), float(y_rel_hi)) * h
    y_jit_lo, y_jit_hi = cfg_strike["jitter_px"]
    base_y += random.uniform(float(y_jit_lo), float(y_jit_hi))

    thick = random.randint(int(cfg_strike["thickness"][0]), int(cfg_strike["thickness"][1]))

    def line(xa, ya, xb, yb, width=thick):
        draw.line([(xa, ya), (xb, yb)], fill=color_rgba, width=width)

    if style == "single":
        line(x0, base_y, x1, base_y)

    elif style == "double":
        gap_lo, gap_hi = cfg_strike["double"]["gap_px"]
        gap = random.uniform(float(gap_lo), float(gap_hi))
        line(x0, base_y - gap, x1, base_y - gap)
        line(x0, base_y + gap, x1, base_y + gap)

    elif style == "dense":
        st_lo, st_hi = cfg_strike["dense"]["strokes"]
        strokes = random.randint(int(st_lo), int(st_hi))
        xj_lo, xj_hi = cfg_strike["dense"]["x_jitter"]
        for _ in range(strokes):
            yy = base_y + random.uniform(-0.35, 0.35) * h * 0.15 + random.uniform(float(y_jit_lo), float(y_jit_hi))
            xa = x0 + random.uniform(float(xj_lo), float(xj_hi))
            xb = x1 - random.uniform(float(xj_lo), float(xj_hi))
            line(xa, yy, xb, yy, width=max(1, thick - 1 + random.randint(0, 1)))

    elif style == "scribble":
        pts_lo, pts_hi = cfg_strike["scribble"]["points"]
        n = random.randint(int(pts_lo), int(pts_hi))
        amp_lo, amp_hi = cfg_strike["scribble"]["amp_rel"]
        amp = random.uniform(float(amp_lo), float(amp_hi)) * h

        xs = np.linspace(x0, x1, n)
        ys = []
        phase = random.uniform(0, np.pi * 2)
        freq = random.uniform(1.2, 2.8)
        for i, xx in enumerate(xs):
            # sine-ish scribble + jitter
            yy = base_y + np.sin(phase + (i / max(1, n - 1)) * np.pi * freq) * amp
            yy += random.uniform(float(y_jit_lo), float(y_jit_hi))
            # clamp inside bbox
            yy = max(y0 + 1, min(y1 - 1, yy))
            ys.append(yy)

        draw.line(list(zip(xs.tolist(), ys)), fill=color_rgba, width=thick)
        

def deep_update(base: Dict[str, Any], overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively merge overrides into base (without mutating inputs)."""
    if not overrides:
        return deepcopy(base)
    out = deepcopy(base)
    stack = [(out, overrides)]
    while stack:
        dst, src = stack.pop()
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                stack.append((dst[k], v))
            else:
                dst[k] = v
    return out


# ----------------------------
# Geometry / Rotation helpers
# ----------------------------

def estimate_rotation_angle(mask: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> float:
    xmin, ymin, xmax, ymax = bbox_xyxy
    xmin = max(0, xmin); ymin = max(0, ymin)
    xmax = min(mask.shape[1], xmax); ymax = min(mask.shape[0], ymax)
    if xmax <= xmin or ymax <= ymin:
        return 0.0

    region = mask[ymin:ymax, xmin:xmax]
    if region.max() == 0:
        return 0.0

    contours, _ = cv2.findContours((region * 255).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    angle = rect[2]

    # normalize to about [-45, 45]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    return float(angle)


def sample_int_jitter(jitter):
    """
    jitter can be:
      - int: symmetric +/- int
      - (lo, hi): inclusive bounds
    """
    if isinstance(jitter, (list, tuple)) and len(jitter) == 2:
        lo, hi = int(jitter[0]), int(jitter[1])
        if lo > hi:
            lo, hi = hi, lo
        return random.randint(lo, hi)
    return random.randint(-int(jitter), int(jitter))


def rotate_points(points, cx, cy, angle_deg):
    # same convention as PIL.rotate(-angle)
    a = np.radians(-angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        rx = cx + dx * ca - dy * sa
        ry = cy + dx * sa + dy * ca
        out.append((float(rx), float(ry)))
    return out


def rect_corners(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


# ----------------------------
# Mask helpers
# ----------------------------

def make_writable_mask(mask_u8: np.ndarray, close_ks: int, dilate_ks: int) -> np.ndarray:
    m = (mask_u8 > 0).astype(np.uint8)

    if close_ks and close_ks > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ks, close_ks))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    if dilate_ks and dilate_ks > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ks, dilate_ks))
        m = cv2.dilate(m, k, iterations=1)

    return m


def build_distance_transform(writable_mask_u8: np.ndarray, dist_l2_mask_size: int) -> np.ndarray:
    m = (writable_mask_u8 > 0).astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, dist_l2_mask_size)


def box_is_safe(
    dist: np.ndarray,
    corners,
    min_dist_px: float = 2.0,
    sample_edge: int = 10,
    sample_interior: int = 3,
    min_ratio: float = 0.90
) -> bool:
    pts = []
    pts.extend(corners)

    # edges
    for i in range(4):
        x1, y1 = corners[i]
        x2, y2 = corners[(i + 1) % 4]
        for t in np.linspace(0, 1, sample_edge):
            pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))

    # interior
    for a in np.linspace(0.2, 0.8, sample_interior):
        for b in np.linspace(0.2, 0.8, sample_interior):
            x = (1-a)*(1-b)*corners[0][0] + a*(1-b)*corners[1][0] + a*b*corners[2][0] + (1-a)*b*corners[3][0]
            y = (1-a)*(1-b)*corners[0][1] + a*(1-b)*corners[1][1] + a*b*corners[2][1] + (1-a)*b*corners[3][1]
            pts.append((x, y))

    ok = 0
    H, W = dist.shape[:2]
    for px, py in pts:
        ix = int(round(px)); iy = int(round(py))
        if 0 <= ix < W and 0 <= iy < H and dist[iy, ix] >= min_dist_px:
            ok += 1

    return (ok / max(1, len(pts))) >= min_ratio


# ----------------------------
# Color helpers
# ----------------------------

def luma(rgb):
    r, g, b = rgb
    return 0.2126*r + 0.7152*g + 0.0722*b


def choose_contrast_color(base_rgb_image: Image.Image, region_xyxy, pen_colors: Dict, surface_color=None):
    x0, y0, x1, y1 = region_xyxy
    crop = np.array(base_rgb_image.crop((x0, y0, x1, y1)))
    if crop.size == 0:
        bg_l = 255.0
    else:
        bg = crop.reshape(-1, 3).mean(axis=0)
        bg_l = luma(tuple(bg.tolist()))

    candidates = []
    if surface_color and surface_color in pen_colors:
        candidates.extend(pen_colors[surface_color])
    for _, vals in pen_colors.items():
        candidates.extend(vals)

    cands = []
    for c in candidates:
        if len(c) >= 3:
            cands.append((int(c[0]), int(c[1]), int(c[2])))
    if not cands:
        return (0, 0, 0)

    return max(cands, key=lambda c: abs(luma(c) - bg_l))


def bbox_from_alpha(rgba_img: Image.Image, alpha_thresh: int, pad: int):
    alpha = np.array(rgba_img.getchannel("A"))
    ys, xs = np.where(alpha > alpha_thresh)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(alpha.shape[1] - 1, x1 + pad)
    y1 = min(alpha.shape[0] - 1, y1 + pad)
    return (int(x0), int(y0), int(x1), int(y1))


# ----------------------------
# Main
# ----------------------------

def draw_text_inside_mask(
    info: Dict[str, Any],
    text_content: str,
    font_files: List[str],
    pen_colors: Dict[str, List[Tuple[int, int, int]]],
    output_path: str = "output.jpg",
    cfg_overrides: Optional[Dict[str, Any]] = None,
):
    cfg = deep_update(DEFAULT_CFG, cfg_overrides)

    # --- load image ---
    image_path = info["image_path"].replace(
        "/home/storage/andy/yasser_ocr/images/",
        "/home/storage/andy/yasser_ocr/handwriting_background_images/",
    )
    base_rgba = Image.open(image_path).convert("RGBA")
    orig_w, orig_h = base_rgba.size

    # --- resize ---
    max_dim = cfg["io"]["max_dim"]
    scale = min(max_dim / orig_w, max_dim / orig_h, 1.0)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    base_rgba = base_rgba.resize((new_w, new_h), Image.LANCZOS)
    base_rgb = base_rgba.convert("RGB")

    # --- decode + resize mask ---
    rle = info["rle"][0]
    mask = mask_util.decode(rle).astype(np.uint8)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    if mask.max() == 0:
        return None, None

    # --- scale bbox/start ---
    xmin, ymin, xmax, ymax = info["bbox"]
    xmin = int(xmin * scale); ymin = int(ymin * scale)
    xmax = int(xmax * scale); ymax = int(ymax * scale)
    start_x = int(info["start_point"][0] * scale)
    start_y = int(info["start_point"][1] * scale)

    xmin = max(0, xmin); ymin = max(0, ymin)
    xmax = min(new_w - 1, xmax); ymax = min(new_h - 1, ymax)
    if xmax <= xmin or ymax <= ymin:
        return None, None

    # --- preprocess mask + distance transform ---
    writable_mask = make_writable_mask(
        mask,
        close_ks=cfg["mask"]["close_ks"],
        dilate_ks=cfg["mask"]["dilate_ks"],
    )
    dist = build_distance_transform(
        writable_mask,
        dist_l2_mask_size=cfg["mask"]["dist_l2_mask_size"],
    )

    # --- rotation (local) ---
    angle = 0.0
    if cfg["rotation"]["enabled"] and cfg["rotation"]["mode"] == "local":
        angle = estimate_rotation_angle(writable_mask, (xmin, ymin, xmax, ymax))

    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0

    # --- fallback passes ---
    for p in cfg["passes"]:
        margin = p["margin"]
        min_dist = p["min_dist"]
        min_ratio = p["min_ratio"]
        font_scale = p["font_scale"]

        x0 = xmin + margin
        y0 = ymin + margin
        x1 = xmax - margin
        y1 = ymax - margin
        if x1 <= x0 or y1 <= y0:
            continue

        surface_color = info.get("surface_color", None)
        pen_rgb = choose_contrast_color(base_rgb, (x0, y0, x1, y1), pen_colors, surface_color)

        # font size heuristic
        region_h = (y1 - y0)
        target_lines = cfg["layout"]["target_lines"]
        base_size = int(region_h / (target_lines * 1.35))
        font_size = int(np.clip(base_size * font_scale, cfg["font"]["min_size"], cfg["font"]["max_size"]))

        font_path = random.choice(font_files)
        font = ImageFont.truetype(font_path, font_size)

        ascent, descent = font.getmetrics()
        line_h = int((ascent + descent) * cfg["layout"]["line_height_mult"])

        layer = Image.new("RGBA", base_rgba.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(layer)

        # ----- spacing knobs -----
        measured_space = float(draw.textlength(" ", font=font))
        space_adv = measured_space * cfg["spacing"]["default_space_scale"]
        add_space_lo, add_space_hi = cfg["spacing"]["additional_space_px"]

        # ----- noise knobs -----
        base_j_lo, base_j_hi = cfg["layout"]["baseline_jitter"]
        ywb_lo, ywb_hi = cfg["noise"]["y_wobble"]
        xsh_lo, xsh_hi = cfg["noise"]["x_shift"]
        ldr_lo, ldr_hi = cfg["noise"]["line_drift_per_word"]

        # ink knobs
        op_lo, op_hi = cfg["ink"]["opacity"]

        cur_x = max(start_x, x0)
        cur_y = max(start_y, y0)
        wrote = False

        for raw_line in text_content.split("\n"):
            words = raw_line.split()
            tokens = augment_words(words, cfg["augment"])  # [(word, is_fake), ...]
            base_line_y = cur_y + random.uniform(base_j_lo, base_j_hi)
            word_idx = 0

            for word, is_fake in tokens:
                # layout advance based on base font (stable wrapping)
                adv_w = float(draw.textlength(word, font=font))

                # ---- per-word local font size jitter ----
                jitter = sample_int_jitter(cfg["noise"]["font_size_jitter_px"])
                local_size = int(np.clip(font_size + jitter, cfg["font"]["min_size"], cfg["font"]["max_size"]))

                # use a per-word font for rendering + accurate bbox
                word_font = font if local_size == font_size else ImageFont.truetype(font_path, local_size)

                # bbox for mask-check should match the font used to draw the word
                l, t, r, b = word_font.getbbox(word)
                gw = float(r - l)
                gh = float(b - t)

                # handwriting noise
                y_wobble = random.uniform(ywb_lo, ywb_hi)
                x_shift = random.uniform(xsh_lo, xsh_hi)
                line_drift = word_idx * random.uniform(ldr_lo, ldr_hi)
                spacing_var = random.uniform(add_space_lo, add_space_hi)

                ax = cur_x + x_shift
                ay = base_line_y + y_wobble + line_drift

                # wrap using base font advance (stable)
                if cfg["layout"]["wrap"] and (ax + adv_w >= x1):
                    cur_x = x0
                    cur_y += line_h
                    base_line_y = cur_y + random.uniform(base_j_lo, base_j_hi)
                    word_idx = 0
                    ax = cur_x + x_shift
                    ay = base_line_y + y_wobble

                if cfg["layout"]["stop_when_out"] and (ay + line_h >= y1):
                    break

                # drawn pixel rect for mask safety
                rx = ax + l
                ry = ay + t
                corners = rotate_points(rect_corners(rx, ry, gw, gh), cx, cy, angle)

                ok = True
                if min_ratio > 0.0 or min_dist > 0.0:
                    ok = box_is_safe(dist, corners, min_dist_px=min_dist, min_ratio=min_ratio)

                if ok:
                    opacity = random.randint(op_lo, op_hi)
                    draw.text(
                        (ax, ay),
                        word,
                        font=word_font,  # <-- draw with jittered font
                        fill=(pen_rgb[0], pen_rgb[1], pen_rgb[2], opacity),
                    )
                    if cfg["strike"]["enabled"] and (is_fake or not cfg["strike"]["only_on_fake"]):
                        # strike color: same pen but with separate opacity range
                        st_op_lo, st_op_hi = cfg["strike"]["opacity"]
                        st_a = random.randint(int(st_op_lo), int(st_op_hi))
                        strike_color = (pen_rgb[0], pen_rgb[1], pen_rgb[2], st_a)

                        # word bbox in *draw coords* (matches your mask bbox math)
                        # rx, ry, gw, gh are already computed from word_font.getbbox(word)
                        word_bbox = (rx, ry, rx + gw, ry + gh)
                        draw_strikethrough(draw, word_bbox, strike_color, cfg["strike"])
                    wrote = True
                    cur_x += adv_w + space_adv + spacing_var  # advance with base font metrics
                    word_idx += 1
                else:
                    cur_x = x0
                    cur_y += line_h
                    base_line_y = cur_y + random.uniform(base_j_lo, base_j_hi)
                    word_idx = 0
                    if cfg["layout"]["stop_when_out"] and (cur_y + line_h >= y1):
                        break

            cur_x = x0
            cur_y += line_h
            if cfg["layout"]["stop_when_out"] and (cur_y + line_h >= y1):
                break

        if not wrote:
            continue

        # rotate layer if needed
        if cfg["rotation"]["enabled"] and abs(angle) > cfg["rotation"]["min_apply_deg"]:
            layer = layer.rotate(-angle, center=(cx, cy), resample=Image.BICUBIC, expand=False)

        bbox = bbox_from_alpha(
            layer,
            alpha_thresh=cfg["bbox"]["alpha_thresh"],
            pad=cfg["bbox"]["pad"],
        )
        if bbox is None:
            continue

        out = Image.alpha_composite(base_rgba, layer).convert("RGB")
        out.save(output_path)
        return out, bbox

    return None, None


# ----------------------------
# Example override usage
# ----------------------------
if __name__ == "__main__":
    with open("/home/storage/andy/yasser_ocr/handwriting_background.json") as f:
        backgrounds = json.load(f)

    bg = random.choice(backgrounds)
    paragraphs = [
    "The morning air still held the coolness of night, and the street was quiet enough to hear distant birds negotiating the day. A delivery truck rumbled past like a lazy thundercloud, then the silence stitched itself back together. Someone somewhere opened a window, and the smell of toast drifted out as if it belonged to everyone.",
    "I used to think motivation was a spark you either had or didn’t, but lately it feels more like a dial you can turn. Some days the dial sticks, and the only trick is to nudge it a little—one small task, one small win—until it clicks into motion. Progress doesn’t always look dramatic; sometimes it just looks like showing up again.",
    "The café was the kind of place that made time feel softer, with mismatched chairs and a chalkboard menu that promised miracles in foam. Conversations floated like paper boats across the room, bumping into laughter and clinking cups. Outside, the rain wrote quiet paragraphs on the glass, and no one seemed in a hurry to finish their sentence.",
    "Good systems don’t remove effort—they remove confusion. A simple checklist, a consistent folder structure, or a habit of naming files the same way can save hours of mental friction. When the basics are predictable, your attention is freed up for the parts that actually require creativity and judgment.",
    "The new team member asked a question that no one had thought to ask in months, and it was like opening a window in a stuffy room. Suddenly, the assumptions that had been holding everything in place looked less like facts and more like habits. It wasn’t uncomfortable so much as clarifying—like realizing you’d been reading in dim light.",
    "Travel isn’t always about distance; sometimes it’s about noticing. The same neighborhood can become a new place when you take a different street, pause at a corner you usually rush past, or try a shop you’ve ignored for years. Curiosity is the smallest kind of ticket, and it’s usually valid close to home.",
    "In the middle of the forest, the path narrowed until it felt like a secret. The trees leaned inward, and the world became a tunnel of green and shadow, with sunlight spilling through in moving coins. Every step sounded louder than it should have, as if the ground was listening.",
    "A clear explanation has three ingredients: a point, a path, and proof. Start with what you’re trying to say, walk the reader through how you got there, and give them something concrete—an example, a number, a story—that makes it believable. Clarity isn’t about using fewer words; it’s about using the right ones.",
    "The city at night felt like a circuit board, lit with tiny decisions: a late bus, a blinking crosswalk, an apartment window where someone was still awake. Somewhere above the noise, a single siren cut through, then faded, leaving the streets to their steady hum. Even the dark seemed busy, making plans.",
    "If you want a habit to last, make it easier to start than to skip. Put the book on your pillow, lay out the shoes by the door, set the document to open on startup—small cues that reduce the gap between intention and action. Consistency is often less about willpower and more about design."
]

    paragraph = paragraphs[0]

    img, bbox = draw_text_inside_mask(bg, paragraph, font_files, pen_colors,
                                     output_path="output.jpg")

    if img is not None:
        d = ImageDraw.Draw(img)
        d.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline="red", width=3)
        img.save("output_with_bbox.jpg")
        print("Saved output.jpg and output_with_bbox.jpg")
    else:
        print("No text written.")


def weighted_choice(weight_map: Dict[str, float]) -> str:
    items = list(weight_map.items())
    labels = [k for k, _ in items]
    weights = [float(w) for _, w in items]
    return random.choices(labels, weights=weights, k=1)[0]


def gen_fake_word(cfg_augment: Dict[str, Any]) -> str:
    # If user provides a vocabulary list, prefer it.
    vocab = cfg_augment.get("fake_words")
    if vocab:
        return random.choice(vocab)

    # Otherwise generate a plausible "word"
    letters = "abcdefghijklmnopqrstuvwxyz"
    L = random.randint(int(cfg_augment["min_len"]), int(cfg_augment["max_len"]))
    w = "".join(random.choice(letters) for _ in range(L))
    # occasional capitalization like a note mistake
    if random.random() < 0.15:
        w = w.capitalize()
    return w


def augment_words(words: List[str], cfg_augment: Dict[str, Any]) -> List[Tuple[str, bool]]:
    """
    Return tokens: (word, is_fake)
    Inserts fake words before some real words.
    """
    out: List[Tuple[str, bool]] = []
    inserts = 0
    max_ins = int(cfg_augment["max_inserts_per_line"])

    for w in words:
        if cfg_augment["enabled"] and inserts < max_ins and random.random() < float(cfg_augment["insert_prob"]):
            out.append((gen_fake_word(cfg_augment), True))
            inserts += 1
        out.append((w, False))

    # Occasionally append an extra fake word at the end
    if cfg_augment["enabled"] and inserts < max_ins and random.random() < (float(cfg_augment["insert_prob"]) * 0.5):
        out.append((gen_fake_word(cfg_augment), True))

    return out


def draw_strikethrough(
    draw: ImageDraw.ImageDraw,
    bbox_xyxy: Tuple[float, float, float, float],
    color_rgba: Tuple[int, int, int, int],
    cfg_strike: Dict[str, Any],
):
    """
    Draws strikethrough within bbox using different styles/densities.
    bbox_xyxy is (x0,y0,x1,y1)
    """
    x0, y0, x1, y1 = bbox_xyxy
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)

    style = weighted_choice(cfg_strike["style_weights"])

    y_rel_lo, y_rel_hi = cfg_strike["y_rel"]
    base_y = y0 + random.uniform(float(y_rel_lo), float(y_rel_hi)) * h
    y_jit_lo, y_jit_hi = cfg_strike["jitter_px"]
    base_y += random.uniform(float(y_jit_lo), float(y_jit_hi))

    thick = random.randint(int(cfg_strike["thickness"][0]), int(cfg_strike["thickness"][1]))

    def line(xa, ya, xb, yb, width=thick):
        draw.line([(xa, ya), (xb, yb)], fill=color_rgba, width=width)

    if style == "single":
        line(x0, base_y, x1, base_y)

    elif style == "double":
        gap_lo, gap_hi = cfg_strike["double"]["gap_px"]
        gap = random.uniform(float(gap_lo), float(gap_hi))
        line(x0, base_y - gap, x1, base_y - gap)
        line(x0, base_y + gap, x1, base_y + gap)

    elif style == "dense":
        st_lo, st_hi = cfg_strike["dense"]["strokes"]
        strokes = random.randint(int(st_lo), int(st_hi))
        xj_lo, xj_hi = cfg_strike["dense"]["x_jitter"]
        for _ in range(strokes):
            yy = base_y + random.uniform(-0.35, 0.35) * h * 0.15 + random.uniform(float(y_jit_lo), float(y_jit_hi))
            xa = x0 + random.uniform(float(xj_lo), float(xj_hi))
            xb = x1 - random.uniform(float(xj_lo), float(xj_hi))
            line(xa, yy, xb, yy, width=max(1, thick - 1 + random.randint(0, 1)))

    elif style == "scribble":
        pts_lo, pts_hi = cfg_strike["scribble"]["points"]
        n = random.randint(int(pts_lo), int(pts_hi))
        amp_lo, amp_hi = cfg_strike["scribble"]["amp_rel"]
        amp = random.uniform(float(amp_lo), float(amp_hi)) * h

        xs = np.linspace(x0, x1, n)
        ys = []
        phase = random.uniform(0, np.pi * 2)
        freq = random.uniform(1.2, 2.8)
        for i, xx in enumerate(xs):
            # sine-ish scribble + jitter
            yy = base_y + np.sin(phase + (i / max(1, n - 1)) * np.pi * freq) * amp
            yy += random.uniform(float(y_jit_lo), float(y_jit_hi))
            # clamp inside bbox
            yy = max(y0 + 1, min(y1 - 1, yy))
            ys.append(yy)

        draw.line(list(zip(xs.tolist(), ys)), fill=color_rgba, width=thick)
        

def deep_update(base: Dict[str, Any], overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Recursively merge overrides into base (without mutating inputs)."""
    if not overrides:
        return deepcopy(base)
    out = deepcopy(base)
    stack = [(out, overrides)]
    while stack:
        dst, src = stack.pop()
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                stack.append((dst[k], v))
            else:
                dst[k] = v
    return out


# ----------------------------
# Geometry / Rotation helpers
# ----------------------------

def estimate_rotation_angle(mask: np.ndarray, bbox_xyxy: Tuple[int, int, int, int]) -> float:
    xmin, ymin, xmax, ymax = bbox_xyxy
    xmin = max(0, xmin); ymin = max(0, ymin)
    xmax = min(mask.shape[1], xmax); ymax = min(mask.shape[0], ymax)
    if xmax <= xmin or ymax <= ymin:
        return 0.0

    region = mask[ymin:ymax, xmin:xmax]
    if region.max() == 0:
        return 0.0

    contours, _ = cv2.findContours((region * 255).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    angle = rect[2]

    # normalize to about [-45, 45]
    if angle < -45:
        angle += 90
    elif angle > 45:
        angle -= 90
    return float(angle)


def sample_int_jitter(jitter):
    """
    jitter can be:
      - int: symmetric +/- int
      - (lo, hi): inclusive bounds
    """
    if isinstance(jitter, (list, tuple)) and len(jitter) == 2:
        lo, hi = int(jitter[0]), int(jitter[1])
        if lo > hi:
            lo, hi = hi, lo
        return random.randint(lo, hi)
    return random.randint(-int(jitter), int(jitter))


def rotate_points(points, cx, cy, angle_deg):
    # same convention as PIL.rotate(-angle)
    a = np.radians(-angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    out = []
    for x, y in points:
        dx, dy = x - cx, y - cy
        rx = cx + dx * ca - dy * sa
        ry = cy + dx * sa + dy * ca
        out.append((float(rx), float(ry)))
    return out


def rect_corners(x, y, w, h):
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


# ----------------------------
# Mask helpers
# ----------------------------

def make_writable_mask(mask_u8: np.ndarray, close_ks: int, dilate_ks: int) -> np.ndarray:
    m = (mask_u8 > 0).astype(np.uint8)

    if close_ks and close_ks > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ks, close_ks))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    if dilate_ks and dilate_ks > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_ks, dilate_ks))
        m = cv2.dilate(m, k, iterations=1)

    return m


def build_distance_transform(writable_mask_u8: np.ndarray, dist_l2_mask_size: int) -> np.ndarray:
    m = (writable_mask_u8 > 0).astype(np.uint8)
    return cv2.distanceTransform(m, cv2.DIST_L2, dist_l2_mask_size)


def box_is_safe(
    dist: np.ndarray,
    corners,
    min_dist_px: float = 2.0,
    sample_edge: int = 10,
    sample_interior: int = 3,
    min_ratio: float = 0.90
) -> bool:
    pts = []
    pts.extend(corners)

    # edges
    for i in range(4):
        x1, y1 = corners[i]
        x2, y2 = corners[(i + 1) % 4]
        for t in np.linspace(0, 1, sample_edge):
            pts.append((x1 + t * (x2 - x1), y1 + t * (y2 - y1)))

    # interior
    for a in np.linspace(0.2, 0.8, sample_interior):
        for b in np.linspace(0.2, 0.8, sample_interior):
            x = (1-a)*(1-b)*corners[0][0] + a*(1-b)*corners[1][0] + a*b*corners[2][0] + (1-a)*b*corners[3][0]
            y = (1-a)*(1-b)*corners[0][1] + a*(1-b)*corners[1][1] + a*b*corners[2][1] + (1-a)*b*corners[3][1]
            pts.append((x, y))

    ok = 0
    H, W = dist.shape[:2]
    for px, py in pts:
        ix = int(round(px)); iy = int(round(py))
        if 0 <= ix < W and 0 <= iy < H and dist[iy, ix] >= min_dist_px:
            ok += 1

    return (ok / max(1, len(pts))) >= min_ratio


# ----------------------------
# Color helpers
# ----------------------------

def luma(rgb):
    r, g, b = rgb
    return 0.2126*r + 0.7152*g + 0.0722*b


def choose_contrast_color(base_rgb_image: Image.Image, region_xyxy, pen_colors: Dict, surface_color=None):
    x0, y0, x1, y1 = region_xyxy
    crop = np.array(base_rgb_image.crop((x0, y0, x1, y1)))
    if crop.size == 0:
        bg_l = 255.0
    else:
        bg = crop.reshape(-1, 3).mean(axis=0)
        bg_l = luma(tuple(bg.tolist()))

    candidates = []
    if surface_color and surface_color in pen_colors:
        candidates.extend(pen_colors[surface_color])
    for _, vals in pen_colors.items():
        candidates.extend(vals)

    cands = []
    for c in candidates:
        if len(c) >= 3:
            cands.append((int(c[0]), int(c[1]), int(c[2])))
    if not cands:
        return (0, 0, 0)

    return max(cands, key=lambda c: abs(luma(c) - bg_l))


def bbox_from_alpha(rgba_img: Image.Image, alpha_thresh: int, pad: int):
    alpha = np.array(rgba_img.getchannel("A"))
    ys, xs = np.where(alpha > alpha_thresh)
    if len(xs) == 0:
        return None
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(alpha.shape[1] - 1, x1 + pad)
    y1 = min(alpha.shape[0] - 1, y1 + pad)
    return (int(x0), int(y0), int(x1), int(y1))


# ----------------------------
# Main
# ----------------------------

def draw_text_inside_mask(
    info: Dict[str, Any],
    text_content: str,
    font_files: List[str],
    pen_colors: Dict[str, List[Tuple[int, int, int]]],
    output_path: str = "output.jpg",
    cfg_overrides: Optional[Dict[str, Any]] = None,
):
    cfg = deep_update(DEFAULT_CFG, cfg_overrides)

    # --- load image ---
    image_path = info["image_path"].replace(
        "/home/storage/andy/yasser_ocr/images/",
        "/home/storage/andy/yasser_ocr/handwriting_background_images/",
    )
    base_rgba = Image.open(image_path).convert("RGBA")
    orig_w, orig_h = base_rgba.size

    # --- resize ---
    max_dim = cfg["io"]["max_dim"]
    scale = min(max_dim / orig_w, max_dim / orig_h, 1.0)
    new_w, new_h = int(orig_w * scale), int(orig_h * scale)
    base_rgba = base_rgba.resize((new_w, new_h), Image.LANCZOS)
    base_rgb = base_rgba.convert("RGB")

    # --- decode + resize mask ---
    rle = info["rle"][0]
    mask = mask_util.decode(rle).astype(np.uint8)
    mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    if mask.max() == 0:
        return None, None

    # --- scale bbox/start ---
    xmin, ymin, xmax, ymax = info["bbox"]
    xmin = int(xmin * scale); ymin = int(ymin * scale)
    xmax = int(xmax * scale); ymax = int(ymax * scale)
    start_x = int(info["start_point"][0] * scale)
    start_y = int(info["start_point"][1] * scale)

    xmin = max(0, xmin); ymin = max(0, ymin)
    xmax = min(new_w - 1, xmax); ymax = min(new_h - 1, ymax)
    if xmax <= xmin or ymax <= ymin:
        return None, None

    # --- preprocess mask + distance transform ---
    writable_mask = make_writable_mask(
        mask,
        close_ks=cfg["mask"]["close_ks"],
        dilate_ks=cfg["mask"]["dilate_ks"],
    )
    dist = build_distance_transform(
        writable_mask,
        dist_l2_mask_size=cfg["mask"]["dist_l2_mask_size"],
    )

    # --- rotation (local) ---
    angle = 0.0
    if cfg["rotation"]["enabled"] and cfg["rotation"]["mode"] == "local":
        angle = estimate_rotation_angle(writable_mask, (xmin, ymin, xmax, ymax))

    cx = (xmin + xmax) / 2.0
    cy = (ymin + ymax) / 2.0

    # --- fallback passes ---
    for p in cfg["passes"]:
        margin = p["margin"]
        min_dist = p["min_dist"]
        min_ratio = p["min_ratio"]
        font_scale = p["font_scale"]

        x0 = xmin + margin
        y0 = ymin + margin
        x1 = xmax - margin
        y1 = ymax - margin
        if x1 <= x0 or y1 <= y0:
            continue

        surface_color = info.get("surface_color", None)
        pen_rgb = choose_contrast_color(base_rgb, (x0, y0, x1, y1), pen_colors, surface_color)

        # font size heuristic
        region_h = (y1 - y0)
        target_lines = cfg["layout"]["target_lines"]
        base_size = int(region_h / (target_lines * 1.35))
        font_size = int(np.clip(base_size * font_scale, cfg["font"]["min_size"], cfg["font"]["max_size"]))

        font_path = random.choice(font_files)
        font = ImageFont.truetype(font_path, font_size)

        ascent, descent = font.getmetrics()
        line_h = int((ascent + descent) * cfg["layout"]["line_height_mult"])

        layer = Image.new("RGBA", base_rgba.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(layer)

        # ----- spacing knobs -----
        measured_space = float(draw.textlength(" ", font=font))
        space_adv = measured_space * cfg["spacing"]["default_space_scale"]
        add_space_lo, add_space_hi = cfg["spacing"]["additional_space_px"]

        # ----- noise knobs -----
        base_j_lo, base_j_hi = cfg["layout"]["baseline_jitter"]
        ywb_lo, ywb_hi = cfg["noise"]["y_wobble"]
        xsh_lo, xsh_hi = cfg["noise"]["x_shift"]
        ldr_lo, ldr_hi = cfg["noise"]["line_drift_per_word"]

        # ink knobs
        op_lo, op_hi = cfg["ink"]["opacity"]

        cur_x = max(start_x, x0)
        cur_y = max(start_y, y0)
        wrote = False

        for raw_line in text_content.split("\n"):
            words = raw_line.split()
            tokens = augment_words(words, cfg["augment"])  # [(word, is_fake), ...]
            base_line_y = cur_y + random.uniform(base_j_lo, base_j_hi)
            word_idx = 0

            for word, is_fake in tokens:
                # layout advance based on base font (stable wrapping)
                adv_w = float(draw.textlength(word, font=font))

                # ---- per-word local font size jitter ----
                jitter = sample_int_jitter(cfg["noise"]["font_size_jitter_px"])
                local_size = int(np.clip(font_size + jitter, cfg["font"]["min_size"], cfg["font"]["max_size"]))

                # use a per-word font for rendering + accurate bbox
                word_font = font if local_size == font_size else ImageFont.truetype(font_path, local_size)

                # bbox for mask-check should match the font used to draw the word
                l, t, r, b = word_font.getbbox(word)
                gw = float(r - l)
                gh = float(b - t)

                # handwriting noise
                y_wobble = random.uniform(ywb_lo, ywb_hi)
                x_shift = random.uniform(xsh_lo, xsh_hi)
                line_drift = word_idx * random.uniform(ldr_lo, ldr_hi)
                spacing_var = random.uniform(add_space_lo, add_space_hi)

                ax = cur_x + x_shift
                ay = base_line_y + y_wobble + line_drift

                # wrap using base font advance (stable)
                if cfg["layout"]["wrap"] and (ax + adv_w >= x1):
                    cur_x = x0
                    cur_y += line_h
                    base_line_y = cur_y + random.uniform(base_j_lo, base_j_hi)
                    word_idx = 0
                    ax = cur_x + x_shift
                    ay = base_line_y + y_wobble

                if cfg["layout"]["stop_when_out"] and (ay + line_h >= y1):
                    break

                # drawn pixel rect for mask safety
                rx = ax + l
                ry = ay + t
                corners = rotate_points(rect_corners(rx, ry, gw, gh), cx, cy, angle)

                ok = True
                if min_ratio > 0.0 or min_dist > 0.0:
                    ok = box_is_safe(dist, corners, min_dist_px=min_dist, min_ratio=min_ratio)

                if ok:
                    opacity = random.randint(op_lo, op_hi)
                    draw.text(
                        (ax, ay),
                        word,
                        font=word_font,  # <-- draw with jittered font
                        fill=(pen_rgb[0], pen_rgb[1], pen_rgb[2], opacity),
                    )
                    if cfg["strike"]["enabled"] and (is_fake or not cfg["strike"]["only_on_fake"]):
                        # strike color: same pen but with separate opacity range
                        st_op_lo, st_op_hi = cfg["strike"]["opacity"]
                        st_a = random.randint(int(st_op_lo), int(st_op_hi))
                        strike_color = (pen_rgb[0], pen_rgb[1], pen_rgb[2], st_a)

                        # word bbox in *draw coords* (matches your mask bbox math)
                        # rx, ry, gw, gh are already computed from word_font.getbbox(word)
                        word_bbox = (rx, ry, rx + gw, ry + gh)
                        draw_strikethrough(draw, word_bbox, strike_color, cfg["strike"])
                    wrote = True
                    cur_x += adv_w + space_adv + spacing_var  # advance with base font metrics
                    word_idx += 1
                else:
                    cur_x = x0
                    cur_y += line_h
                    base_line_y = cur_y + random.uniform(base_j_lo, base_j_hi)
                    word_idx = 0
                    if cfg["layout"]["stop_when_out"] and (cur_y + line_h >= y1):
                        break

            cur_x = x0
            cur_y += line_h
            if cfg["layout"]["stop_when_out"] and (cur_y + line_h >= y1):
                break

        if not wrote:
            continue

        # rotate layer if needed
        if cfg["rotation"]["enabled"] and abs(angle) > cfg["rotation"]["min_apply_deg"]:
            layer = layer.rotate(-angle, center=(cx, cy), resample=Image.BICUBIC, expand=False)

        bbox = bbox_from_alpha(
            layer,
            alpha_thresh=cfg["bbox"]["alpha_thresh"],
            pad=cfg["bbox"]["pad"],
        )
        if bbox is None:
            continue

        out = Image.alpha_composite(base_rgba, layer).convert("RGB")
        out.save(output_path)
        return out, bbox

    return None, None


# ----------------------------
# Example override usage
# ----------------------------
if __name__ == "__main__":
    with open("/home/storage/andy/yasser_ocr/handwriting_background.json") as f:
        backgrounds = json.load(f)

    bg = random.choice(backgrounds)
    paragraphs = [
    "The morning air still held the coolness of night, and the street was quiet enough to hear distant birds negotiating the day. A delivery truck rumbled past like a lazy thundercloud, then the silence stitched itself back together. Someone somewhere opened a window, and the smell of toast drifted out as if it belonged to everyone.",
    "I used to think motivation was a spark you either had or didn’t, but lately it feels more like a dial you can turn. Some days the dial sticks, and the only trick is to nudge it a little—one small task, one small win—until it clicks into motion. Progress doesn’t always look dramatic; sometimes it just looks like showing up again.",
    "The café was the kind of place that made time feel softer, with mismatched chairs and a chalkboard menu that promised miracles in foam. Conversations floated like paper boats across the room, bumping into laughter and clinking cups. Outside, the rain wrote quiet paragraphs on the glass, and no one seemed in a hurry to finish their sentence.",
    "Good systems don’t remove effort—they remove confusion. A simple checklist, a consistent folder structure, or a habit of naming files the same way can save hours of mental friction. When the basics are predictable, your attention is freed up for the parts that actually require creativity and judgment.",
    "The new team member asked a question that no one had thought to ask in months, and it was like opening a window in a stuffy room. Suddenly, the assumptions that had been holding everything in place looked less like facts and more like habits. It wasn’t uncomfortable so much as clarifying—like realizing you’d been reading in dim light.",
    "Travel isn’t always about distance; sometimes it’s about noticing. The same neighborhood can become a new place when you take a different street, pause at a corner you usually rush past, or try a shop you’ve ignored for years. Curiosity is the smallest kind of ticket, and it’s usually valid close to home.",
    "In the middle of the forest, the path narrowed until it felt like a secret. The trees leaned inward, and the world became a tunnel of green and shadow, with sunlight spilling through in moving coins. Every step sounded louder than it should have, as if the ground was listening.",
    "A clear explanation has three ingredients: a point, a path, and proof. Start with what you’re trying to say, walk the reader through how you got there, and give them something concrete—an example, a number, a story—that makes it believable. Clarity isn’t about using fewer words; it’s about using the right ones.",
    "The city at night felt like a circuit board, lit with tiny decisions: a late bus, a blinking crosswalk, an apartment window where someone was still awake. Somewhere above the noise, a single siren cut through, then faded, leaving the streets to their steady hum. Even the dark seemed busy, making plans.",
    "If you want a habit to last, make it easier to start than to skip. Put the book on your pillow, lay out the shoes by the door, set the document to open on startup—small cues that reduce the gap between intention and action. Consistency is often less about willpower and more about design."
]

    paragraph = paragraphs[0]

    img, bbox = draw_text_inside_mask(bg, paragraph, font_files, pen_colors,
                                     output_path="output.jpg")

    if img is not None:
        d = ImageDraw.Draw(img)
        d.rectangle([bbox[0], bbox[1], bbox[2], bbox[3]], outline="red", width=3)
        img.save("output_with_bbox.jpg")
        print("Saved output.jpg and output_with_bbox.jpg")
    else:
        print("No text written.")
