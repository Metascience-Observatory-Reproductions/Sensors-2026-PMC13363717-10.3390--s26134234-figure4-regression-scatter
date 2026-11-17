"""Consistency checks that need no generator beyond the controls in checks 3 and 4.

Reads only the CSV files in this folder (see extract_figure4.py for how they were made).
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
pub = list(csv.DictReader(open(HERE / (HERE.name + ".csv"))))
grid = list(csv.DictReader(open(HERE / "figure4_gridlines.csv")))
panels = list(csv.DictReader(open(HERE / "figure4_panels.csv")))
t5 = {r["Method"]: r for r in csv.DictReader(open(HERE / "table5_overall_performance.csv", encoding="utf-8"))}
names = [p["model"] for p in panels]
printed_r2 = np.array([float(p["R2 (printed in panel)"]) for p in panels])
printed_rmse = np.array([float(p["RMSE (printed in panel)"]) for p in panels])

true = np.array([[float(r["True Value (read from axis)"]) for r in pub if int(r["panel"]) == k] for k in range(1, 10)])
pred = np.array([[float(r["Predicted Value (read from axis)"]) for r in pub if int(r["panel"]) == k] for k in range(1, 10)])


def amap(p, ax):
    v, pp = np.array([(float(g["tick_value"]), float(g["position_pt"]))
                      for g in grid if int(g["panel"]) == p and g["axis"] == ax]).T
    B, A = np.polyfit(v, pp, 1)
    return A, B, np.abs(A + B * v - pp).max()


print("1. Axis calibration (least-squares line through the labelled grid lines)")
for k in range(1, 10):
    Ay, By, ry = amap(k, "y")
    Ax, Bx, rx = amap(k, "x")
    print(f"   panel {k} {names[k-1]:<22} pt per unit: y {abs(By):.4f}, x {Bx:.4f}; "
          f"largest grid-line residual {max(ry, rx):.1e} pt; {sum(1 for r in grid if int(r['panel'])==k)} labelled grid lines")

print("2. Plotted values in data units (read from the axes)")
for k in range(9):
    print(f"   {names[k]:<22} True Value mean {true[k].mean():.3f} SD {true[k].std(ddof=1):.3f} "
          f"min {true[k].min():.2f} max {true[k].max():.2f}; Predicted Value mean {pred[k].mean():.3f} SD {pred[k].std(ddof=1):.3f}")
print(f"   True Values below 0: {int((true < 0).sum())} of {true.size}; above 2: {int((true > 2).sum())}")

# 3. control: does any other seed or stream offset give the first panel's True Values?
y1 = np.array([float(r["True Value y (PDF pt)"]) for r in pub if int(r["panel"]) == 1])
Ay, By, _ = amap(1, "y")


def worst(draws):
    return np.abs(y1 - (Ay + By * draws)).max()


hits = [s for s in range(2000) if worst(np.random.RandomState(s).normal(1.0, 0.5, 200)) < 1e-3]
print(f"3. Control, other seeds: seeds 0-1999 whose first 200 normal(1.0, 0.5) draws put panel 1's True Values "
      f"within 1e-3 pt: {hits}")
print(f"   Median over seeds 0-199 of the largest miss: "
      f"{np.median([worst(np.random.RandomState(s).normal(1.0, 0.5, 200)) for s in range(200)]):.1f} pt")
s42 = np.random.RandomState(42).standard_normal(4000)
offs = [o for o in range(0, 3800) if worst(1.0 + 0.5 * s42[o:o + 200]) < 1e-3]
print(f"   Control, other stream offsets of seed 42 (0-3799): offsets giving panel 1: {offs}")
offs_all = []
for k in range(1, 10):
    yk = np.array([float(r["True Value y (PDF pt)"]) for r in pub if int(r["panel"]) == k])
    Ayk, Byk, _ = amap(k, "y")
    offs_all.append([o for o in range(0, 3800) if np.abs(yk - (Ayk + Byk * (1.0 + 0.5 * s42[o:o + 200]))).max() < 1e-3])
print(f"   Stream offset of each panel's True Values: {[o[0] if o else None for o in offs_all]}")

print("4. The nine panels' True Values are different samples")
c = np.corrcoef(true)
off = c[~np.eye(9, dtype=bool)]
print(f"   pairwise correlations between panels: min {off.min():.3f}, max {off.max():.3f}")
same = sum(int((np.abs(true[a] - true[b]) < 2e-5).sum()) for a in range(9) for b in range(a + 1, 9))
print(f"   sample positions with the same True Value (within 2e-5) in two different panels: {same} of {36 * 200}")

print("5. Printed R2 and RMSE vs the plotted points (R2 = 1 - SSE/SST, RMSE = sqrt(mean squared error), as in the paper's Eqs. 33 and 35)")
print(f"   {'method':<22}{'R2 printed':>11}{'R2 points':>11}{'RMSE printed':>14}{'RMSE points':>13}{'MAE Table 5':>13}{'MAE points':>12}")
for k in range(9):
    e = true[k] - pred[k]
    r2 = 1 - (e ** 2).sum() / ((true[k] - true[k].mean()) ** 2).sum()
    mae5 = float(t5[names[k].replace("Proposed Method", "Proposed method")]["MAE ↓"].split("±")[0])
    ok = (t5[names[k].replace("Proposed Method", "Proposed method")]["R2↑"].split("±")[0] == f"{printed_r2[k]}") and (t5[names[k].replace("Proposed Method", "Proposed method")]["RMSE ↓"].split("±")[0] == f"{printed_rmse[k]}")
    print(f"   {names[k]:<22}{printed_r2[k]:>11.4f}{r2:>11.4f}{printed_rmse[k]:>14.4f}{np.sqrt((e**2).mean()):>13.4f}{mae5:>13.4f}{np.abs(e).mean():>12.4f}   printed = Table 5: {ok}")

print("6. Variance of the true target implied by Table 5 (R2 = 1 - RMSE^2 / Var(y), so Var(y) = RMSE^2 / (1 - R2))")
imp = printed_rmse ** 2 / (1 - printed_r2)
print("   implied Var(y): " + ", ".join(f"{v:.4f}" for v in imp))
print(f"   range {imp.min():.4f} to {imp.max():.4f}; plotted True Values have variance {np.mean([t.var(ddof=1) for t in true]):.4f}")
for m in ("Informer", "TimesNet", "Ct-PatchTST"):
    r = t5[m]
    v = float(r["RMSE ↓"].split("±")[0]) ** 2 / (1 - float(r["R2↑"].split("±")[0]))
    print(f"   {m} (Table 5 only): implied Var(y) {v:.4f}")

print("7. Noise scale of the Predicted Value axis (fit of Predicted = True + s * z_noise, z_noise = the 200 draws after the True Values)")
rs = np.random.RandomState(42)
for k in range(9):
    t = rs.normal(1.0, 0.5, 200)
    z = rs.standard_normal(200)
    s = np.sum(z * (pred[k] - t)) / np.sum(z * z)
    print(f"   {names[k]:<22} s = {s:.6f}   s / printed RMSE = {s / printed_rmse[k]:.3f}   max |fit residual| {np.abs(pred[k] - t - s * z).max():.1e} data units")

print("8. Sample sizes")
print(f"   Plotted points per panel: {true.shape[1]}. Paper: 263,520 samples, test set 15% -> {0.15 * 263520:,.0f}.")
