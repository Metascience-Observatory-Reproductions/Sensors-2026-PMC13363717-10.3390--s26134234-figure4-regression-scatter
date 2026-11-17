"""Regenerate the plotted points of Figure 4 of the paper with NumPy only.

Figure 4 shows nine scatter panels (one per method), each with 200 points: "True Value" on the
vertical axis and "Predicted Value" on the horizontal axis. The recipe that reproduces them:

    np.random.seed(42)
    for each panel, in order ARIMA, XGBoost, ..., Proposed Method:
        true  = np.random.normal(1.0, 0.5, 200)             # True Value
        noise = np.random.normal(0.0, s_panel, 200)         # s_panel: one fitted scale per panel
        pred  = true + noise                                 # Predicted Value

The published values are the marker positions stored in the PDF (page 22, PDF points), read by
extract_figure4.py. The data values are mapped to PDF points with the figure's own labelled grid
lines (figure4_gridlines.csv): position = A + B * value, a least-squares line per panel and axis.
Both the readout and the map are therefore parameter-free for the True Value axis (mean 1.0 and
SD 0.5 are round numbers); the Predicted Value axis has one fitted noise scale per panel.

Writes compare.csv and exits non-zero unless every marker coordinate is within TOL points.
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TOL = 1e-3            # PDF points. The coordinates are stored as 32-bit floats near 100-500 pt
                      # (spacing 1.5e-5 to 3e-5) after the publisher's PDF processing.
SEED = 42
N = 200
TRUE_MEAN, TRUE_SD = 1.0, 0.5
# Noise SD of the Predicted Value axis, one per panel, fitted by least squares on that panel's
# 200 points (checks.py repeats the fit and prints the unrounded values).
NOISE_SD = [0.248583, 0.207635, 0.193195, 0.189416, 0.171501, 0.163214, 0.147736, 0.149166, 0.128234]

published = list(csv.DictReader(open(HERE / (HERE.name + ".csv"))))
grid = list(csv.DictReader(open(HERE / "figure4_gridlines.csv")))
models = {}
for r in published:
    models[int(r["panel"])] = r["model"]


def axis_map(panel, axis):
    rows = [(float(g["tick_value"]), float(g["position_pt"]))
            for g in grid if int(g["panel"]) == panel and g["axis"] == axis]
    v, p = np.array(rows).T
    B, A = np.polyfit(v, p, 1)
    return A, B


rs = np.random.RandomState(SEED)
out = []
n_ok = {"y": 0, "x": 0}
worst = {"y": 0.0, "x": 0.0}
for panel in range(1, 10):
    true = rs.normal(TRUE_MEAN, TRUE_SD, N)                  # stream positions 400*(panel-1) + 0..199
    noise = rs.normal(0.0, NOISE_SD[panel - 1], N)            # and + 200..399
    pred = true + noise
    Ay, By = axis_map(panel, "y")
    Ax, Bx = axis_map(panel, "x")
    gen_y = Ay + By * true
    gen_x = Ax + Bx * pred
    rows = [r for r in published if int(r["panel"]) == panel]
    assert len(rows) == N
    for i, r in enumerate(rows):
        py, px = float(r["True Value y (PDF pt)"]), float(r["Predicted Value x (PDF pt)"])
        dy, dx = py - gen_y[i], px - gen_x[i]
        n_ok["y"] += abs(dy) <= TOL
        n_ok["x"] += abs(dx) <= TOL
        worst["y"], worst["x"] = max(worst["y"], abs(dy)), max(worst["x"], abs(dx))
        out.append([panel, models[panel], i,
                    repr(py), repr(float(gen_y[i])), "0" if dy == 0 else f"{dy:.2e}",
                    repr(px), repr(float(gen_x[i])), "0" if dx == 0 else f"{dx:.2e}",
                    repr(float(true[i])), repr(float(pred[i]))])

with open(HERE / "compare.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["panel", "model", "sample",
                "True Value y_published", "True Value y_generated", "True Value y_diff",
                "Predicted Value x_published", "Predicted Value x_generated", "Predicted Value x_diff",
                "True Value (generated, data units)", "Predicted Value (generated, data units)"])
    w.writerows(out)

total = len(out)
print(f"True Value (vertical axis): {n_ok['y']} of {total} marker y-coordinates within {TOL} pt "
      f"(largest difference {worst['y']:.2e} pt); no fitted parameter besides the axis map")
print(f"Predicted Value (horizontal axis): {n_ok['x']} of {total} marker x-coordinates within {TOL} pt "
      f"(largest difference {worst['x']:.2e} pt); one fitted noise SD per panel")
ok = n_ok["y"] + n_ok["x"]
print(f"{ok} of {2 * total} plotted marker coordinates reproduced within {TOL} pt (PDF coordinate precision)")
sys.exit(0 if ok == 2 * total else 1)
