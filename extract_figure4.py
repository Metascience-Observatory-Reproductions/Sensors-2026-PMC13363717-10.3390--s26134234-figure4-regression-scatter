"""Read the plotted points of Figure 4 (page 22) from the vector PDF of the paper.

Needs PyMuPDF (`pip install pymupdf`) and the open-access PDF at sources/sensors-26-04234.pdf
(PMC Open Access: https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf).
Writes, next to this script:
  <repo>.csv               one row per plotted marker: PDF page coordinates and axis readings
  figure4_panels.csv       per panel: title, printed R2 and RMSE
  figure4_gridlines.csv    per panel and axis: position (PDF points) of every labelled grid line
`replay.py` and `checks.py` read only these CSV files, so this step is not needed to rerun them.
"""
import csv
import re
import sys
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "sensors-26-04234.pdf"
PAGE = 21          # 0-based: PDF page 22
MARKER_FILL = (0.3, 0.45, 0.69)   # the blue scatter markers
GRID_GREY = 0.69                   # light grey grid lines (frame lines are black)
OUT_MAIN = HERE / (HERE.name + ".csv")

doc = fitz.open(PDF)
page = doc[PAGE]
draws = page.get_drawings()

# --- panel frames: the black axes rectangle of each subplot --------------------------------
hl = sorted({(round(d["rect"].x0, 1), round(d["rect"].x1, 1)) for d in draws
             if d["type"] == "s" and d["rect"].height < 0.01 and 90 < d["rect"].width < 110
             and max(d["color"] or (1,)) < 0.01})
vl = sorted({(round(d["rect"].y0, 1), round(d["rect"].y1, 1)) for d in draws
             if d["type"] == "s" and d["rect"].width < 0.01 and 90 < d["rect"].height < 110
             and max(d["color"] or (1,)) < 0.01})
assert len(hl) == 3 and len(vl) == 3, (hl, vl)
panels = [(x0, y0, x1, y1) for (y0, y1) in vl for (x0, x1) in hl]    # row-major

def panel_of(x, y):
    for k, (x0, y0, x1, y1) in enumerate(panels):
        if x0 - 1 <= x <= x1 + 1 and y0 - 1 <= y <= y1 + 1:
            return k
    return None

# --- markers in drawing order, first 200 per panel (a 201st is the legend symbol) -----------
per = {k: [] for k in range(9)}
for d in draws:
    f = d.get("fill")
    if f and tuple(round(v, 2) for v in f) == MARKER_FILL and d["rect"].width < 5:
        r = d["rect"]
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        k = panel_of(cx, cy)
        if k is not None:
            per[k].append((cx, cy))
assert all(len(v) == 201 for v in per.values()), {k: len(v) for k, v in per.items()}
pts = {k: v[:200] for k, v in per.items()}

# --- text: titles, printed statistics, tick labels --------------------------------------------
words = page.get_text("words")
blocks = page.get_text("blocks")
info = []
for k, (x0, y0, x1, y1) in enumerate(panels):
    title = [b[4].strip() for b in blocks if x0 - 5 <= b[0] and b[2] <= x1 + 5 and y0 - 20 <= b[1] <= y0 - 1]
    stats = [b[4] for b in blocks if x0 <= b[0] <= x0 + 20 and y0 <= b[1] <= y0 + 10 and "R2" in b[4]]
    m = re.search(r"R2 = ([\d.]+)\s+RMSE = ([\d.]+)", stats[0].replace("\n", " "))
    info.append((title[0], float(m.group(1)), float(m.group(2))))

def tick_values(labels, ascending):
    """Signed values of tick labels; the text layer drops the minus sign, so labels before
    the '0.0' label (in increasing order of value) are negative."""
    labels = sorted(labels)
    if not ascending:
        labels = labels[::-1]
    zero = [i for i, (_, t) in enumerate(labels) if float(t) == 0.0]
    return [(c, -float(t) if zero and i < zero[0] else float(t)) for i, (c, t) in enumerate(labels)]

grid_rows = []
cal = {}
for k, (x0, y0, x1, y1) in enumerate(panels):
    gy = np.array(sorted({d["rect"].y0 for d in draws if d["type"] == "s" and d["rect"].height < 0.01
                          and d["rect"].width > 90 and abs(d["color"][0] - GRID_GREY) < 0.02
                          and y0 - 1 <= d["rect"].y0 <= y1 + 1 and x0 - 1 <= d["rect"].x0 <= x0 + 1}))
    gx = np.array(sorted({d["rect"].x0 for d in draws if d["type"] == "s" and d["rect"].width < 0.01
                          and d["rect"].height > 90 and abs(d["color"][0] - GRID_GREY) < 0.02
                          and x0 - 1 <= d["rect"].x0 <= x1 + 1 and y0 - 1 <= d["rect"].y0 <= y0 + 1}))
    yl = [((w[1] + w[3]) / 2, w[4]) for w in words if x0 - 25 < w[2] <= x0 + 1
          and y0 - 6 <= (w[1] + w[3]) / 2 <= y1 + 6 and re.fullmatch(r"\d(\.\d)?", w[4])]
    xl = [((w[0] + w[2]) / 2, w[4]) for w in words if y1 - 1 < w[1] < y1 + 12
          and x0 - 8 <= (w[0] + w[2]) / 2 <= x1 + 8 and re.fullmatch(r"\d(\.\d)?", w[4])]
    for axis, labels, grid, asc in (("y", yl, gy, False), ("x", xl, gx, True)):
        for c, v in tick_values(labels, asc):
            pos = grid[np.abs(grid - c).argmin()]
            grid_rows.append((k + 1, info[k][0], axis, v, repr(float(pos))))

with open(HERE / "figure4_gridlines.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["panel", "model", "axis", "tick_value", "position_pt"])
    w.writerows(grid_rows)
with open(HERE / "figure4_panels.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["panel", "model", "R2 (printed in panel)", "RMSE (printed in panel)"])
    for k, (t, r2, rm) in enumerate(info):
        w.writerow([k + 1, t, r2, rm])

# --- axis readings of the markers (least-squares line through the labelled grid lines) ----------
fit = {}
for k in range(9):
    for axis in "xy":
        rows = [(float(r[3]), float(r[4])) for r in grid_rows if r[0] == k + 1 and r[2] == axis]
        v, p = np.array(rows).T
        B, A = np.polyfit(v, p, 1)
        fit[(k, axis)] = (A, B)

with open(OUT_MAIN, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["panel", "model", "sample",
                "Predicted Value x (PDF pt)", "True Value y (PDF pt)",
                "Predicted Value (read from axis)", "True Value (read from axis)"])
    for k in range(9):
        Ax, Bx = fit[(k, "x")]
        Ay, By = fit[(k, "y")]
        for i, (cx, cy) in enumerate(pts[k]):
            w.writerow([k + 1, info[k][0], i, repr(float(cx)), repr(float(cy)),
                        f"{(cx - Ax) / Bx:.6f}", f"{(cy - Ay) / By:.6f}"])
print("wrote", OUT_MAIN.name, "with", sum(len(v) for v in pts.values()), "markers")
