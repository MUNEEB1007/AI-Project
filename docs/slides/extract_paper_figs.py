"""Crops figures out of the paper PDFs in 'Research Papers/' (provided by the team) into docs/slides/paper_figs/.
Uses PyMuPDF. For each caption it takes the vector/raster graphics sitting just above the caption.

    .\\.venv\\Scripts\\python.exe -W ignore docs\\slides\\extract_paper_figs.py
"""
import glob
import json
import os
import re

import pymupdf

ROOT = "Research Papers"
OUT = os.path.join("docs", "slides", "paper_figs")
os.makedirs(OUT, exist_ok=True)

PAPERS = {
    "dreamerv2": glob.glob(os.path.join(ROOT, "DreamerV2", "*.pdf"))[0],
    "harmony": [f for f in glob.glob(os.path.join(ROOT, "HarmonyDream*", "*.pdf")) if "PPT-" not in f][0],
    "storm": glob.glob(os.path.join(ROOT, "STORM*", "*.pdf"))[0],
    "dreamerv3": glob.glob(os.path.join(ROOT, "DreamerV3*", "*.pdf"))[0],
}
# (paper, page, caption prefix, output name)
TARGETS = [
    ("dreamerv2", 3, "Figure 2", "dreamerv2_fig2_world_model"),
    ("dreamerv2", 5, "Figure 3", "dreamerv2_fig3_actor_critic"),
    ("harmony", 2, "Figure 1", "harmony_fig1_multitask"),
    ("harmony", 3, "Figure 2", "harmony_fig2_analysis"),
    ("harmony", 4, "Figure 3", "harmony_fig3_reward_coef"),
    ("harmony", 5, "Figure 4", "harmony_fig4_overview"),
    ("harmony", 7, "Figure 6", "harmony_fig6_curves"),
    ("harmony", 8, "Figure 8", "harmony_fig8_dreamerv3"),
    ("harmony", 8, "Figure 9", "harmony_fig9_atari"),
    ("storm", 4, "Figure 2", "storm_fig2_structure"),
    ("dreamerv3", 3, "Figure 3", "dreamerv3_fig3_training"),
]


def figure_rect(page, caption_prefix):
    cap = None
    for b in page.get_text("blocks"):
        t = b[4].strip().replace("\n", " ")
        if t.startswith(caption_prefix) and re.match(rf"^{re.escape(caption_prefix)}\s*[.:]", t):
            cap = pymupdf.Rect(b[:4])
            break
    if cap is None:
        return None, None
    cands = []
    for d in page.get_drawings():
        r = pymupdf.Rect(d["rect"])
        if r.height > 1 or r.width > 1:
            cands.append(r)
    for im in page.get_image_info():
        cands.append(pymupdf.Rect(im["bbox"]))
    cands = [r for r in cands if r.y1 <= cap.y0 + 2 and r.y1 > cap.y0 - 520 and r.width < page.rect.width * 0.99]
    if not cands:
        return None, cap
    cands.sort(key=lambda r: -r.y1)
    u = pymupdf.Rect(cands[0])
    changed = True
    while changed:
        changed = False
        for r in cands:
            grown = pymupdf.Rect(u.x0 - 14, u.y0 - 14, u.x1 + 14, u.y1 + 14)
            if grown.intersects(r) and not u.contains(r):
                u |= r
                changed = True
    # include text labels that sit inside / touching the figure area
    for b in page.get_text("blocks"):
        rb = pymupdf.Rect(b[:4])
        if rb.y1 <= cap.y0 - 1 and pymupdf.Rect(u.x0 - 6, u.y0 - 6, u.x1 + 6, u.y1 + 6).intersects(rb) and rb.height < 40:
            u |= rb
    u = pymupdf.Rect(u.x0 - 5, u.y0 - 5, u.x1 + 5, cap.y0 - 2) & page.rect
    return u, cap


manifest = {}
docs = {k: pymupdf.open(v) for k, v in PAPERS.items()}
# manual clip rectangles (PDF points) where the automatic grouping missed part of the figure
OVERRIDE = {"harmony_fig4_overview": (62, 62, 548, 184), "harmony_fig8_dreamerv3": (62, 66, 548, 178),
            "harmony_fig9_atari": (52, 206, 292, 298), "harmony_fig2_analysis": (55, 60, 540, 196)}
for paper, pno, cap, name in TARGETS:
    page = docs[paper][pno - 1]
    rect, capr = figure_rect(page, cap)
    if name in OVERRIDE:
        rect = pymupdf.Rect(*OVERRIDE[name])
    if rect is None:
        print("NOT FOUND:", name)
        continue
    pix = page.get_pixmap(matrix=pymupdf.Matrix(3.5, 3.5), clip=rect, alpha=False)
    path = os.path.join(OUT, name + ".png")
    pix.save(path)
    manifest[name] = {"paper": paper, "page": pno, "caption": cap, "w": pix.width, "h": pix.height}
    print(f"{name}: {pix.width}x{pix.height}  rect={tuple(round(v) for v in rect)}")
with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)

