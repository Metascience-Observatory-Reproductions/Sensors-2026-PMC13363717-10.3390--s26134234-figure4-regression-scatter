"""Overlay the generated values on Figure 4 of the article PDF (page 22).

Left: the figure as published. Right: the same figure with
  - every published point that replay.py reproduces circled in red,
  - the generated value drawn as a black cross: x = generated Predicted Value, y = generated
    True Value, both converted to PDF points with the figure's own axis calibration
    (compare.csv, columns *_generated),
  - extracted points that are not reproduced circled in grey (there are none here),
  - each panel labelled with its stream positions and constants.

Writes overlays/figure_4_overlay.png and a close-up of the first panel,
overlays/figure_4_zoom_arima.png. Needs PyMuPDF, NumPy, matplotlib and sources/sensors-26-04234.pdf.
Run replay.py first: it writes compare.csv. This script only reads the CSV files and replay.py's
constants (it does not import or run replay.py).
"""
import ast
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "sensors-26-04234.pdf"
POINTS = HERE / (HERE.name + ".csv")
OUT = HERE / "overlays"
PAGE = 21            # 0-based: PDF page 22
ZOOM = 6             # render scale (pixels per pt)
TOL = 1e-3           # PDF points, as in replay.py
RED = "#d62728"
GEN = "np.random.seed(42); normal()"


def replay_constant(name):
    """A literal constant of replay.py, read without running it."""
    for node in ast.parse((HERE / "replay.py").read_text()).body:
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == name:
                return ast.literal_eval(node.value)
            if isinstance(t, ast.Tuple) and name in [e.id for e in t.elts]:
                return ast.literal_eval(node.value)[[e.id for e in t.elts].index(name)]
    raise KeyError(name)


def render(page, clip, zoom=ZOOM):
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=clip)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]


def panel_frames(page):
    """Black axes rectangles of the nine panels (row-major), as in extract_figure4.py."""
    draws = page.get_drawings()
    hl = sorted({(round(d["rect"].x0, 1), round(d["rect"].x1, 1)) for d in draws
                 if d["type"] == "s" and d["rect"].height < 0.01 and 90 < d["rect"].width < 110
                 and max(d["color"] or (1,)) < 0.01})
    vl = sorted({(round(d["rect"].y0, 1), round(d["rect"].y1, 1)) for d in draws
                 if d["type"] == "s" and d["rect"].width < 0.01 and 90 < d["rect"].height < 110
                 and max(d["color"] or (1,)) < 0.01})
    return [(x0, y0, x1, y1) for (y0, y1) in vl for (x0, x1) in hl]


def load():
    """One dict per extracted point: page position, generated position, reproduced or not."""
    cmp_ = {(int(r["panel"]), int(r["sample"])): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    pts = []
    for r in csv.DictReader(open(POINTS)):
        key = (int(r["panel"]), int(r["sample"]))
        p = {"panel": key[0], "sample": key[1], "model": r["model"],
             "x": float(r["Predicted Value x (PDF pt)"]), "y": float(r["True Value y (PDF pt)"])}
        c = cmp_.get(key)
        p["ok"] = False
        if c:
            gx, gy = float(c["Predicted Value x_generated"]), float(c["True Value y_generated"])
            dx, dy = p["x"] - gx, p["y"] - gy
            p.update(gx=gx, gy=gy, dx=dx, dy=dy, ok=abs(dx) <= TOL and abs(dy) <= TOL)
        pts.append(p)
    return pts


def main():
    OUT.mkdir(exist_ok=True)
    pts = load()
    sd = replay_constant("NOISE_SD")
    n_draw = replay_constant("N")
    mu, sig = replay_constant("TRUE_MEAN"), replay_constant("TRUE_SD")
    rep = [p for p in pts if p["ok"]]
    other = [p for p in pts if not p["ok"]]
    doc = fitz.open(PDF)
    page = doc[PAGE]
    frames = panel_frames(page)

    xs, ys = [p["x"] for p in pts], [p["y"] for p in pts]
    # crop: all nine panels with titles, tick labels and axis labels (the legend boxes are inside the frames)
    clip = fitz.Rect(min(xs) - 40, min(ys) - 28, max(xs) + 16, max(ys) + 26) & page.rect
    img = render(page, clip)

    w_in = 7.5 * clip.width / max(clip.width, clip.height) + 0.4
    h_in = 7.5 * clip.height / max(clip.width, clip.height) + 1.0
    fp = w_in / clip.width * 72          # figure points per PDF point
    ring_s = (3.6 * fp) ** 2             # ring diameter 3.6 pt (dot diameter is 2 pt)
    cross_s = (2.2 * fp) ** 2

    fig, axes = plt.subplots(1, 2, figsize=(2 * w_in, h_in), dpi=140)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 4 as published", fontsize=11)
    axes[1].set_title(f"Figure 4: {len(rep)} of {len(pts)} dots reproduced by NumPy {GEN}", fontsize=10.5)
    ax = axes[1]
    if other:
        ax.scatter([p["x"] for p in other], [p["y"] for p in other], s=ring_s, facecolors="none",
                   edgecolors="0.55", linewidths=0.5)
    ax.scatter([p["x"] for p in rep], [p["y"] for p in rep], s=ring_s, facecolors="none",
               edgecolors=RED, linewidths=0.45)
    ax.scatter([p["gx"] for p in rep], [p["gy"] for p in rep], s=cross_s, marker="+", color="black",
               linewidths=0.4)
    for k, (fx0, fy0, fx1, fy1) in enumerate(frames):
        k0 = 2 * n_draw * k
        label = (f"draws {k0}-{k0 + n_draw - 1}:\n{mu:g} + {sig:g} z\n"
                 f"draws {k0 + n_draw}-{k0 + 2 * n_draw - 1}:\nnoise {sd[k]:g} z")
        ax.annotate(label, (fx0 + 4, fy0 + 24), ha="left", va="top", fontsize=4.6, color=RED,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=RED, lw=0.4, alpha=0.9))
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RED, label="published dot, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55",
               label="published dot, not reproduced" + ("" if other else " (none)")),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False)
    worst = max(max(abs(p["dx"]), abs(p["dy"])) for p in rep)
    fig.text(0.5, 0.045, f"max |published - generated| in this figure: {worst:.1e} PDF pt "
                         f"(Predicted Value and True Value axes)", ha="center", fontsize=7.5, color="0.3")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.95, bottom=0.1, wspace=0.02)
    fig.savefig(OUT / "figure_4_overlay.png")
    plt.close(fig)

    # close-up of panel 1 (ARIMA): the densest-looking panel
    zp = [p for p in pts if p["panel"] == 1]
    fx0, fy0, fx1, fy1 = frames[0]
    zc = fitz.Rect(fx0 - 26, fy0 - 1.5, fx1 + 4, fy1 + 15)
    zimg = render(page, zc, 12)
    zw = 6.0
    zh = zw * zc.height / zc.width
    fzs = zw / zc.width * 72
    fz, axz = plt.subplots(figsize=(zw, zh + 0.7), dpi=170)
    axz.imshow(zimg, extent=[zc.x0, zc.x1, zc.y1, zc.y0], interpolation="lanczos")
    zr = [p for p in zp if p["ok"]]
    axz.scatter([p["x"] for p in zr], [p["y"] for p in zr], s=(3.6 * fzs) ** 2, facecolors="none",
                edgecolors=RED, linewidths=0.7)
    axz.scatter([p["gx"] for p in zr], [p["gy"] for p in zr], s=(2.4 * fzs) ** 2, marker="+", color="black",
                linewidths=0.6)
    axz.set_xlim(zc.x0, zc.x1)
    axz.set_ylim(zc.y1, zc.y0)
    axz.axis("off")
    axz.set_title(f"Figure 4, panel 1 (ARIMA), close-up: {len(zr)} of {len(zp)} dots reproduced\n"
                  "red ring = published dot, black + = generated value", fontsize=8)
    fz.tight_layout()
    fz.savefig(OUT / "figure_4_zoom_arima.png")
    plt.close(fz)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
