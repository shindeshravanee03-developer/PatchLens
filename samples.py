"""
Procedural Industrial Inspection Demo Suites
---------------------------------------------
Generates crisp, realistic 512x512 synthetic photography for 4 real-world CV
inspection domains (PCB Circuit Board, Woven Textile, Precision Bearing, Pill Blister).
Normal references include realistic micro-variation (lighting shifts, grain, tiny offsets)
so the memory bank behaves authentically. Query samples cover missing parts, scratches,
stains, cracks, tears, solder bridges, and color contamination.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


SIZE = 512


def _add_lighting_and_grain(
    img: Image.Image,
    rng: np.random.Generator,
    brightness: float = 1.0,
    grad_strength: float = 14.0,
    grain: float = 2.8,
) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = rng.uniform(0.25, 0.75) * w
    cy = rng.uniform(0.25, 0.75) * h
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (0.85 * max(h, w))
    vignette = (1.0 - np.clip(rad, 0.0, 1.0)) * grad_strength - (grad_strength * 0.45)
    noise = rng.normal(0.0, grain, size=(h, w, 1)).astype(np.float32)
    arr = arr * brightness + vignette[..., None] + noise
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _render_pcb(rng: np.random.Generator, defect: str | None = None) -> Image.Image:
    img = Image.new("RGB", (SIZE, SIZE), (17, 68, 49))
    draw = ImageDraw.Draw(img)

    # Subtle fiberglass weave texture
    arr = np.asarray(img, dtype=np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    weave = ((np.sin(xx * 0.8) * np.sin(yy * 0.8)) * 4.0).astype(np.float32)
    arr[..., 1] += weave
    arr[..., 2] += weave * 0.4
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Outer silkscreen border
    draw.rectangle([18, 18, SIZE - 18, SIZE - 18], outline=(215, 228, 220), width=2)

    # Corner mounting holes
    for hx, hy in [(42, 42), (SIZE - 42, 42), (42, SIZE - 42), (SIZE - 42, SIZE - 42)]:
        draw.ellipse([hx - 20, hy - 20, hx + 20, hy + 20], fill=(198, 166, 92), outline=(145, 118, 56), width=2)
        draw.ellipse([hx - 11, hy - 11, hx + 11, hy + 11], fill=(20, 24, 26))

    # Copper traces under solder mask (brighter emerald-gold lines)
    trace_color = (45, 126, 86)
    traces = [
        [(90, 120), (195, 120), (225, 150), (225, 195)],
        [(90, 148), (180, 148), (210, 178), (210, 200)],
        [(90, 340), (190, 340), (220, 310), (220, 285)],
        [(422, 140), (330, 140), (300, 170), (300, 198)],
        [(422, 260), (330, 260), (315, 260)],
        [(422, 340), (345, 340), (315, 310), (315, 290)],
        [(135, 390), (245, 390), (245, 325)],
        [(285, 325), (285, 390), (390, 390)],
        [(256, 72), (256, 175)],
        [(120, 250), (185, 250)],
    ]
    for pts in traces:
        draw.line(pts, fill=trace_color, width=6, joint="curve")
        draw.line(pts, fill=(65, 155, 108), width=2, joint="curve")

    # Gold contact pads row at bottom
    for i in range(10):
        px = 104 + i * 32
        draw.rounded_rectangle([px, 440, px + 18, 476], radius=4, fill=(214, 178, 86), outline=(148, 118, 52))

    # Vias
    for vx, vy in [(135, 120), (150, 340), (370, 140), (382, 340), (175, 250), (256, 98), (340, 260)]:
        draw.ellipse([vx - 6, vy - 6, vx + 6, vy + 6], fill=(208, 175, 92))
        draw.ellipse([vx - 3, vy - 3, vx + 3, vy + 3], fill=(16, 20, 22))

    # Central QFP IC pads
    ic_x0, ic_y0, ic_x1, ic_y1 = 198, 198, 314, 314
    for i in range(7):
        off = ic_x0 + 12 + i * 15
        # Top & bottom pads
        draw.rectangle([off - 4, ic_y0 - 20, off + 4, ic_y0 + 4], fill=(196, 198, 202))
        draw.rectangle([off - 4, ic_y1 - 4, off + 4, ic_y1 + 20], fill=(196, 198, 202))
        # Left & right pads
        draw.rectangle([ic_x0 - 20, off - 4, ic_x0 + 4, off + 4], fill=(196, 198, 202))
        draw.rectangle([ic_x1 - 4, off - 4, ic_x1 + 20, off + 4], fill=(196, 198, 202))

    if defect != "missing_ic":
        # QFP dark epoxy package + pin-1 dot + laser label
        draw.rounded_rectangle([ic_x0, ic_y0, ic_x1, ic_y1], radius=8, fill=(28, 31, 36), outline=(58, 63, 72), width=2)
        draw.rounded_rectangle([ic_x0 + 6, ic_y0 + 6, ic_x1 - 6, ic_y1 - 6], radius=5, fill=(34, 37, 43))
        draw.ellipse([ic_x0 + 14, ic_y0 + 14, ic_x0 + 26, ic_y0 + 26], fill=(185, 190, 196))
        draw.rectangle([ic_x0 + 22, ic_y0 + 50, ic_x1 - 22, ic_y0 + 56], fill=(155, 162, 170))
        draw.rectangle([ic_x0 + 28, ic_y0 + 66, ic_x1 - 36, ic_y0 + 71], fill=(120, 128, 136))
    else:
        # Empty exposed silkscreen outline and bare pads
        draw.rectangle([ic_x0 + 8, ic_y0 + 8, ic_x1 - 8, ic_y1 - 8], outline=(210, 224, 214), width=2)
        draw.ellipse([ic_x0 + 42, ic_y0 + 42, ic_x1 - 42, ic_y1 - 42], outline=(90, 135, 108), width=2)

    # SMD capacitors & resistors
    def draw_smd(x, y, w, h, body=(165, 128, 72), vertical=False):
        if vertical:
            draw.rounded_rectangle([x, y, x + w, y + h], radius=3, fill=body, outline=(40, 40, 42))
            draw.rectangle([x, y, x + w, y + 9], fill=(210, 214, 220))
            draw.rectangle([x, y + h - 9, x + w, y + h], fill=(210, 214, 220))
        else:
            draw.rounded_rectangle([x, y, x + w, y + h], radius=3, fill=body, outline=(40, 40, 42))
            draw.rectangle([x, y, x + 9, y + h], fill=(210, 214, 220))
            draw.rectangle([x + w - 9, y, x + w, y + h], fill=(210, 214, 220))

    draw_smd(88, 108, 42, 22, body=(175, 132, 74))
    draw_smd(88, 140, 42, 20, body=(42, 46, 52))
    draw_smd(88, 240, 42, 20, body=(175, 132, 74))
    draw_smd(88, 330, 42, 22, body=(42, 46, 52))
    draw_smd(378, 130, 42, 22, body=(175, 132, 74))
    draw_smd(378, 250, 42, 22, body=(42, 46, 52))
    draw_smd(378, 330, 42, 22, body=(175, 132, 74))
    draw_smd(135, 378, 22, 42, body=(175, 132, 74), vertical=True)
    draw_smd(355, 378, 22, 42, body=(42, 46, 52), vertical=True)

    # Top crystal oscillator (silver can)
    draw.rounded_rectangle([226, 78, 286, 128], radius=10, fill=(192, 198, 205), outline=(120, 128, 136), width=2)
    draw.rounded_rectangle([234, 86, 278, 118], radius=7, fill=(215, 220, 226))

    # Defect injection
    if defect == "scratch_trace":
        draw.line([(106, 188), (186, 302)], fill=(218, 164, 96), width=6)
        draw.line([(108, 186), (188, 300)], fill=(248, 218, 164), width=2)
        draw.line([(125, 215), (170, 265)], fill=(28, 22, 18), width=2)
    elif defect == "burn_stain":
        overlay = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for r, alpha in [(42, 110), (30, 170), (18, 225)]:
            od.ellipse([388 - r, 210 - r, 388 + r, 210 + r], fill=(32, 18, 12, alpha))
        od.ellipse([376, 198, 404, 224], fill=(165, 82, 26, 130))
        overlay = overlay.filter(ImageFilter.GaussianBlur(5))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    elif defect == "solder_bridge":
        # Big messy metallic solder blob bridging IC pins on right side
        draw.ellipse([306, 226, 344, 268], fill=(235, 240, 248), outline=(110, 118, 128), width=2)
        draw.ellipse([315, 234, 330, 248], fill=(255, 255, 255))
        # Stray copper speck near top-left
        draw.ellipse([156, 164, 172, 180], fill=(232, 92, 66))

    # Slight realistic alignment jitter for normal variation
    dx = int(rng.integers(-2, 3))
    dy = int(rng.integers(-2, 3))
    if dx or dy:
        img = img.transform(img.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy), fillcolor=(17, 68, 49))

    return _add_lighting_and_grain(img, rng, brightness=float(rng.uniform(0.95, 1.05)), grad_strength=16.0, grain=3.2)


def _render_textile(rng: np.random.Generator, defect: str | None = None) -> Image.Image:
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    phase_x = float(rng.uniform(0, math.pi * 2))
    phase_y = float(rng.uniform(0, math.pi * 2))
    period = 16.0

    # Twill / plain weave pattern
    warp = 0.5 + 0.5 * np.sin((xx + phase_x) * (2 * math.pi / period))
    weft = 0.5 + 0.5 * np.sin((yy + phase_y) * (2 * math.pi / period))
    checker = ((np.floor((xx + phase_x) / (period / 2)) + np.floor((yy + phase_y) / (period / 2))) % 2)
    weave = np.where(checker == 0, warp * 0.85 + weft * 0.25, weft * 0.85 + warp * 0.25)

    # Rich slate-indigo woven fabric base
    r = 46 + weave * 56
    g = 62 + weave * 66
    b = 92 + weave * 78
    arr = np.stack([r, g, b], axis=-1)
    # Fine thread fiber noise
    arr += rng.normal(0.0, 5.5, size=arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    if defect == "torn_weave":
        # Jagged frayed tear revealing dark backing + loose white threads
        pts = [(210, 220), (245, 232), (278, 250), (308, 286), (276, 272), (240, 256), (206, 240)]
        draw.polygon(pts, fill=(14, 15, 19))
        for i in range(18):
            t = i / 17.0
            sx = int(212 + t * 90)
            sy = int(226 + t * 52)
            draw.line([(sx, sy - 6), (sx + int(rng.integers(-10, 11)), sy + int(rng.integers(8, 26)))], fill=(224, 228, 236), width=2)
    elif defect == "oil_stain":
        overlay = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.ellipse([155, 150, 275, 268], fill=(18, 16, 12, 165))
        od.ellipse([180, 175, 248, 245], fill=(12, 10, 8, 210))
        overlay = overlay.filter(ImageFilter.GaussianBlur(12))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    elif defect == "foreign_fiber":
        draw.line([(310, 120), (336, 168), (355, 206), (342, 248), (376, 280)], fill=(238, 198, 68), width=5, joint="curve")
        draw.line([(312, 122), (338, 170), (357, 208), (344, 250), (378, 282)], fill=(255, 240, 180), width=2, joint="curve")

    return _add_lighting_and_grain(img, rng, brightness=float(rng.uniform(0.95, 1.05)), grad_strength=14.0, grain=2.5)


def _render_bearing(rng: np.random.Generator, defect: str | None = None) -> Image.Image:
    cx, cy = SIZE / 2.0, SIZE / 2.0
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    dx = xx - cx
    dy = yy - cy
    r = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)

    # Dark anodized inspection mat background
    bg_noise = rng.normal(0.0, 2.5, size=(SIZE, SIZE))
    bg = np.stack([26 + bg_noise, 30 + bg_noise, 38 + bg_noise], axis=-1)

    # Brushed radial machined steel
    angle_shift = float(rng.uniform(0, 2 * math.pi))
    sheen = 0.5 + 0.5 * np.cos(2.0 * (ang + angle_shift))
    radial_grooves = np.sin(r * 0.9) * 5.0 + rng.normal(0.0, 2.2, size=(SIZE, SIZE))
    metal_val = 148 + sheen * 54 + radial_grooves
    # Bevel shading
    outer_bevel = (r >= 175) & (r <= 190)
    inner_bevel = (r >= 76) & (r <= 90)
    metal_val = np.where(outer_bevel, metal_val - 28, metal_val)
    metal_val = np.where(inner_bevel, metal_val - 32, metal_val)
    metal = np.stack([metal_val * 0.97, metal_val * 0.99, metal_val * 1.03], axis=-1)

    ring_mask = (r >= 76) & (r <= 190)
    arr = np.where(ring_mask[..., None], metal, bg)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Subtle outer & inner edge highlights
    draw.ellipse([cx - 190, cy - 190, cx + 190, cy + 190], outline=(95, 102, 112), width=3)
    draw.ellipse([cx - 76, cy - 76, cx + 76, cy + 76], outline=(82, 88, 98), width=3)

    # 6 uniform bolt holes around the ring
    for i in range(6):
        theta = i * (2 * math.pi / 6) + 0.2
        bx = cx + math.cos(theta) * 134
        by = cy + math.sin(theta) * 134
        draw.ellipse([bx - 18, by - 18, bx + 18, by + 18], fill=(102, 108, 118))
        draw.ellipse([bx - 13, by - 13, bx + 13, by + 13], fill=(24, 28, 36))

    if defect == "edge_chip":
        # Chipped jagged notch missing from upper-right outer rim
        notch = [(376, 102), (430, 82), (452, 152), (402, 178), (382, 146)]
        draw.polygon(notch, fill=(26, 30, 38))
        draw.line([(376, 102), (382, 146), (402, 178)], fill=(68, 72, 78), width=4)
    elif defect == "rust_spot":
        overlay = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.ellipse([155, 290, 228, 360], fill=(154, 72, 26, 195))
        od.ellipse([170, 306, 212, 344], fill=(116, 46, 14, 225))
        for _ in range(16):
            rx = int(rng.integers(150, 232))
            ry = int(rng.integers(286, 362))
            rr = int(rng.integers(3, 9))
            od.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], fill=(138, 58, 18, 180))
        overlay = overlay.filter(ImageFilter.GaussianBlur(3))
        img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    elif defect == "hairline_crack":
        pts = [(275, 112), (294, 142), (318, 168), (344, 182), (366, 216)]
        draw.line(pts, fill=(18, 18, 22), width=5)
        draw.line([(x + 2, y) for x, y in pts], fill=(235, 240, 248), width=1)

    return _add_lighting_and_grain(img, rng, brightness=float(rng.uniform(0.96, 1.04)), grad_strength=10.0, grain=2.4)


def _render_blister(rng: np.random.Generator, defect: str | None = None) -> Image.Image:
    # Brushed silver pharmaceutical foil tray
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    brushed = np.sin(yy * 0.45) * 4.0 + rng.normal(0.0, 2.4, size=(SIZE, SIZE))
    base = np.stack([186 + brushed, 192 + brushed, 200 + brushed], axis=-1)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Foil card border & crimp edge
    draw.rounded_rectangle([24, 24, SIZE - 24, SIZE - 24], radius=22, fill=(196, 202, 210), outline=(128, 136, 146), width=4)
    for x in range(44, SIZE - 44, 18):
        draw.line([(x, 30), (x, 42)], fill=(154, 162, 172), width=2)
        draw.line([(x, SIZE - 42), (x, SIZE - 30)], fill=(154, 162, 172), width=2)

    cols = [172, 340]
    rows = [126, 256, 386]

    idx = 0
    for ry in rows:
        for cx in cols:
            idx += 1
            # Pocket depression ring
            draw.rounded_rectangle([cx - 64, ry - 40, cx + 64, ry + 40], radius=34, fill=(138, 145, 156), outline=(104, 112, 122), width=3)
            draw.rounded_rectangle([cx - 56, ry - 32, cx + 56, ry + 32], radius=28, fill=(92, 98, 108))

            if defect == "missing_pill" and idx == 4:
                # Empty foil pocket
                draw.rounded_rectangle([cx - 46, ry - 22, cx + 46, ry + 22], radius=20, fill=(122, 128, 138))
                continue

            if defect == "wrong_color_pill" and idx == 2:
                # Contaminated red-amber capsule
                left_col = (212, 54, 48)
                right_col = (242, 168, 52)
            else:
                left_col = (44, 128, 218)
                right_col = (238, 244, 250)

            # Capsule halves
            draw.rounded_rectangle([cx - 46, ry - 21, cx + 46, ry + 21], radius=21, fill=right_col, outline=(72, 82, 96), width=1)
            draw.rounded_rectangle([cx - 46, ry - 21, cx + 2, ry + 21], radius=21, fill=left_col)
            draw.rectangle([cx - 8, ry - 21, cx + 2, ry + 21], fill=left_col)
            draw.line([(cx + 2, ry - 20), (cx + 2, ry + 20)], fill=(120, 128, 140), width=1)
            # Gloss highlight
            draw.rounded_rectangle([cx - 34, ry - 14, cx + 32, ry - 7], radius=4, fill=(255, 255, 255))

            if defect == "cracked_pill" and idx == 5:
                # Crushed fracture & spilled powder granules
                draw.polygon([(cx - 12, ry - 20), (cx + 18, ry - 20), (cx + 6, ry + 4), (cx - 18, ry + 20), (cx - 34, ry + 2)], fill=(70, 56, 48))
                for _ in range(18):
                    px = int(cx + rng.integers(-40, 40))
                    py = int(ry + rng.integers(-18, 22))
                    draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(246, 244, 232))

    return _add_lighting_and_grain(img, rng, brightness=float(rng.uniform(0.96, 1.04)), grad_strength=11.0, grain=2.2)


DATASET_CATALOG: Dict[str, Dict] = {
    "pcb": {
        "id": "pcb",
        "title": "PCB Circuit Board",
        "subtitle": "Missing IC, copper scratch, burn stain & solder bridge",
        "icon": "cpu",
        "renderer": _render_pcb,
        "queries": [
            ("pcb_normal_check.png", None, "Normal"),
            ("pcb_missing_ic.png", "missing_ic", "Missing Component"),
            ("pcb_scratch_trace.png", "scratch_trace", "Trace Scratch"),
            ("pcb_burn_stain.png", "burn_stain", "Thermal Burn"),
            ("pcb_solder_bridge.png", "solder_bridge", "Solder Bridge"),
        ],
    },
    "textile": {
        "id": "textile",
        "title": "Woven Textile",
        "subtitle": "Torn weave, oil stain & foreign yellow fiber",
        "icon": "grid",
        "renderer": _render_textile,
        "queries": [
            ("textile_normal_check.png", None, "Normal"),
            ("textile_torn_weave.png", "torn_weave", "Torn Weave"),
            ("textile_oil_stain.png", "oil_stain", "Oil Stain"),
            ("textile_foreign_fiber.png", "foreign_fiber", "Foreign Fiber"),
        ],
    },
    "bearing": {
        "id": "bearing",
        "title": "Precision Bearing",
        "subtitle": "Chipped rim, corrosion spot & hairline crack",
        "icon": "disc",
        "renderer": _render_bearing,
        "queries": [
            ("bearing_normal_check.png", None, "Normal"),
            ("bearing_edge_chip.png", "edge_chip", "Edge Chip"),
            ("bearing_rust_spot.png", "rust_spot", "Corrosion"),
            ("bearing_hairline_crack.png", "hairline_crack", "Hairline Crack"),
        ],
    },
    "blister": {
        "id": "blister",
        "title": "Pill Blister Pack",
        "subtitle": "Missing capsule, wrong color & cracked shell",
        "icon": "pill",
        "renderer": _render_blister,
        "queries": [
            ("blister_normal_check.png", None, "Normal"),
            ("blister_missing_pill.png", "missing_pill", "Missing Pill"),
            ("blister_wrong_color.png", "wrong_color_pill", "Wrong Color"),
            ("blister_cracked_pill.png", "cracked_pill", "Cracked Shell"),
        ],
    },
}


def list_datasets() -> List[Dict]:
    return [
        {
            "id": meta["id"],
            "title": meta["title"],
            "subtitle": meta["subtitle"],
            "icon": meta["icon"],
            "ref_count": 3,
            "query_count": len(meta["queries"]),
            "labels": [q[2] for q in meta["queries"]],
        }
        for meta in DATASET_CATALOG.values()
    ]


def generate_dataset(dataset_id: str) -> Tuple[List[Tuple[str, Image.Image]], List[Tuple[str, Image.Image, str]]]:
    if dataset_id not in DATASET_CATALOG:
        raise ValueError(f"Unknown dataset '{dataset_id}'")
    meta = DATASET_CATALOG[dataset_id]
    renderer = meta["renderer"]

    refs: List[Tuple[str, Image.Image]] = []
    for i in range(3):
        rng = np.random.default_rng(1000 + hash(dataset_id) % 97 * 10 + i)
        refs.append((f"{dataset_id}_ref_0{i + 1}.png", renderer(rng, defect=None)))

    queries: List[Tuple[str, Image.Image, str]] = []
    for j, (fname, defect_key, label) in enumerate(meta["queries"]):
        rng = np.random.default_rng(5000 + hash(dataset_id) % 97 * 10 + j)
        queries.append((fname, renderer(rng, defect=defect_key), label))

    return refs, queries
