# Reproducing data in "A Multisource Hardware Sensing Signal Fusion Network for Robust State Prediction and Anomaly Perception" with a random number generator

**Summary**

- All 1,800 plotted points of Figure 4 (nine regression scatter panels, 200 points each) have coordinates equal to NumPy `np.random.seed(42)` draws, mapped onto the figure's axes. The match is to within 0.001 PDF points, about 1e-5 of a data unit.
- Recipe, per panel in order (ARIMA ... Proposed Method): `true = normal(1.0, 0.5, 200)`, then `pred = true + normal(0, s, 200)`. The True Value axis uses only round numbers (mean 1.0, SD 0.5). The Predicted Value axis needs one fitted noise scale `s` per panel.
- The paper presents the panels as "Regression comparison between predicted and true values for different methods" on the sensor dataset (Figure 4 caption). It does not say they were drawn from a generator.
- The R² and RMSE printed in each panel (equal to Table 5) are not the R² and RMSE of the plotted points. For ARIMA the printed RMSE is 0.3045; the plotted points give 0.2457.
- The values are vector coordinates read from the PDF, not printed digits. Reproduction is to PDF coordinate precision (3,600 coordinates), not to a printed rounding step. The auto-generated kit under "Generator details" uses a far tighter tolerance and so counts only 1 of 1,789 as reproduced (see Technical notes).

## Paper

Yufei Li, Junxian Zhao, Yi Wei, Xichen Wang, Yaqing Yang, Yang Yang, Yan Zhan. "A Multisource Hardware Sensing Signal Fusion Network for Robust State Prediction and Anomaly Perception". *Sensors* 2026, 26(13), 4234.
DOI: [10.3390/s26134234](https://doi.org/10.3390/s26134234). Europe PMC: [PMC13363717](https://europepmc.org/article/PMC/PMC13363717).

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Dataset

Figure 4 (PDF page 22) has nine scatter panels, one per method: ARIMA, XGBoost, LightGBM, LSTM, TCN, Transformer, Attention Fusion, Multimodal Transformer, Proposed Method. Each panel plots 200 points with "True Value" on the vertical axis and "Predicted Value" on the horizontal axis, plus the printed `R2` and `RMSE`. The paper says of the figure:

- Caption: "Regression comparison between predicted and true values for different methods, demonstrating that the proposed method produces predictions closest to the ideal y=x line with the highest R2 and lowest RMSE."
- 4.2 Overall Performance Comparison: "As shown in Table 5 and Figure 4, the MAE, RMSE, and MAPE of ARIMA are 0.2187, 0.3045, and 18.62%, respectively, while its R2 is only 0.7134."
- 3.1 Data Collection: "The dataset used in this study was collected from an edge-computing and digital production operation test platform of an intelligent equipment manufacturing enterprise located in Shijiazhuang, Hebei Province, China".
- 3.3 Problem Formulation: "The mathematical target variable y for this regression task is strictly defined as the service availability score of the edge-computing system."
- 4.1.2: "every model utilized the exact same chronological data split for training, validation, and testing". 4.1.1: "For the final performance evaluation, the model was tested exclusively on the untouched chronological test set."
- Data Availability Statement: "The data presented in this study are available upon request from the corresponding author."

The simulation and randomness sentences in the paper concern training ("random masking", "Gaussian perturbations", "different random initialization seeds"). None says the plotted points were generated.

## Finding

```python
import numpy as np

# Noise SD of the Predicted Value axis, one per panel:
# ARIMA, XGBoost, LightGBM, LSTM, TCN, Transformer, Attention Fusion, Multimodal Transformer, Proposed Method
s = [0.248583, 0.207635, 0.193195, 0.189416, 0.171501, 0.163214, 0.147736, 0.149166, 0.128234]

# Axis map of each panel, PDF points = A + B * value (page 22 grid lines), as (A, B)
y_map = [(160.75610351562503, -29.623975481305827), (161.9788011823382, -27.012684413365),
         (166.94676862444194, -31.76260375976562), (298.42612893240795, -27.89921896798272),
         (293.4960501534598, -27.4782191685268), (293.7175707135882, -28.552411760602737),
         (434.75806535993297, -31.226715087890614), (431.5669853573753, -24.148876371837822),
         (435.6996954055058, -32.31619349888391)]       # True Value, vertical axis
x_map = [(211.48634883335654, 29.623967851911267), (344.008056640625, 27.01269531250006),
         (472.7845284598214, 31.7625994001116), (207.7369130452474, 27.899215698242195),
         (346.41138712565095, 27.478240966796946), (479.9343159993487, 28.552398681640728),
         (205.32556152343744, 31.226719447544642), (342.2610534667968, 24.14888610839847),
         (471.8727882021948, 32.316190011160714)]       # Predicted Value, horizontal axis

np.random.seed(42)
for panel in range(9):
    true = np.random.normal(1.0, 0.5, 200)              # True Value, data units (stream 400*panel + 0-199)
    noise = np.random.normal(0.0, s[panel], 200)        # noise (stream 400*panel + 200-399)
    pred = true + noise                                 # Predicted Value, data units
    y_pt = y_map[panel][0] + y_map[panel][1] * true     # True Value y-coordinate, PDF pt
    x_pt = x_map[panel][0] + x_map[panel][1] * pred     # Predicted Value x-coordinate, PDF pt
    print(panel + 1, y_pt[:3], x_pt[:3])
```

- The nine panels use consecutive blocks of 400 draws from one seeded stream: the True Values of panel 1 are stream positions 0-199, panel 2 400-599, and so on to panel 9 at 3200-3399 (`checks.py`, check 3). The 200 draws between them are the noise of the Predicted Values.
- True Values: mean 1.0 and SD 0.5, with no fitted parameter. 36 of the 1,800 are below 0 and 44 above 2 (check 2).
- Predicted Values: the noise scale `s` is fitted per panel (0.1282 to 0.2486, check 7). One parameter fits 200 points per panel, to about 1e-5 of a data unit. I found no rule linking `s` to the printed RMSE (the ratio varies from 0.816 to 0.896).
- Data values are mapped onto the page with each panel's labelled grid lines (`figure4_gridlines.csv`): position = A + B x value, least squares, residual under 5e-5 pt (check 1).
- The paper does not say that the plotted values were simulated.

`python replay.py` prints:

```
True Value (vertical axis): 1800 of 1800 marker y-coordinates within 0.001 pt (largest difference 2.95e-04 pt); no fitted parameter besides the axis map
Predicted Value (horizontal axis): 1800 of 1800 marker x-coordinates within 0.001 pt (largest difference 3.06e-04 pt); one fitted noise SD per panel
3600 of 3600 plotted marker coordinates reproduced within 0.001 pt (PDF coordinate precision)
```

## Published vs generated values

The published values are marker centres read from the vector PDF (`extract_figure4.py`); positions are in PDF points. First and last sample of every panel; all 200 are in `compare.csv`, which also gives the generated values in data units.

<table>
<tr><th rowspan="2">Panel (method)</th><th rowspan="2">sample</th><th colspan="3">True Value (vertical axis, PDF pt)</th><th colspan="3">Predicted Value (horizontal axis, PDF pt)</th></tr>
<tr><th>published</th><th>generated</th><th>diff</th><th>published</th><th>generated</th><th>diff</th></tr>
<tr><td>1 ARIMA</td><td>0</td><td>123.7748</td><td>123.7748</td><td>6.70e-06</td><td>251.1024</td><td>251.1024</td><td>-3.68e-06</td></tr>
<tr><td>1 ARIMA</td><td>199</td><td>148.0617</td><td>148.0618</td><td>-5.30e-05</td><td>233.2960</td><td>233.2960</td><td>2.82e-06</td></tr>
<tr><td>2 XGBoost</td><td>0</td><td>156.5010</td><td>156.5010</td><td>4.73e-06</td><td>353.7317</td><td>353.7316</td><td>1.79e-05</td></tr>
<tr><td>2 XGBoost</td><td>199</td><td>129.8701</td><td>129.8702</td><td>-6.53e-05</td><td>376.2836</td><td>376.2836</td><td>-2.99e-05</td></tr>
<tr><td>3 LightGBM</td><td>0</td><td>120.2830</td><td>120.2830</td><td>-6.99e-06</td><td>528.0352</td><td>528.0353</td><td>-4.72e-05</td></tr>
<tr><td>3 LightGBM</td><td>199</td><td>126.0909</td><td>126.0908</td><td>8.41e-05</td><td>522.0117</td><td>522.0114</td><td>2.93e-04</td></tr>
<tr><td>4 LSTM</td><td>0</td><td>268.7801</td><td>268.7801</td><td>1.33e-05</td><td>231.8505</td><td>231.8505</td><td>-5.42e-06</td></tr>
<tr><td>4 LSTM</td><td>199</td><td>279.6902</td><td>279.6903</td><td>-1.43e-04</td><td>222.6255</td><td>222.6255</td><td>-3.40e-05</td></tr>
<tr><td>5 TCN</td><td>0</td><td>268.5306</td><td>268.5307</td><td>-2.56e-05</td><td>380.3362</td><td>380.3362</td><td>2.63e-06</td></tr>
<tr><td>5 TCN</td><td>199</td><td>265.7252</td><td>265.7250</td><td>1.92e-04</td><td>370.6720</td><td>370.6720</td><td>-7.70e-05</td></tr>
<tr><td>6 Transformer</td><td>0</td><td>274.8041</td><td>274.8041</td><td>-4.83e-06</td><td>507.2563</td><td>507.2563</td><td>1.66e-05</td></tr>
<tr><td>6 Transformer</td><td>199</td><td>258.2003</td><td>258.2002</td><td>6.26e-05</td><td>515.7749</td><td>515.7748</td><td>7.06e-05</td></tr>
<tr><td>7 Attention Fusion</td><td>0</td><td>414.8001</td><td>414.8001</td><td>1.31e-05</td><td>216.6264</td><td>216.6264</td><td>-3.91e-05</td></tr>
<tr><td>7 Attention Fusion</td><td>199</td><td>411.2119</td><td>411.2116</td><td>2.54e-04</td><td>230.2611</td><td>230.2611</td><td>6.12e-06</td></tr>
<tr><td>8 Multimodal Transformer</td><td>0</td><td>405.1984</td><td>405.1984</td><td>1.48e-05</td><td>361.7573</td><td>361.7573</td><td>-2.42e-05</td></tr>
<tr><td>8 Multimodal Transformer</td><td>199</td><td>409.2926</td><td>409.2928</td><td>-2.03e-04</td><td>366.1105</td><td>366.1106</td><td>-5.53e-05</td></tr>
<tr><td>9 Proposed Method</td><td>0</td><td>400.3914</td><td>400.3914</td><td>7.90e-07</td><td>509.2175</td><td>509.2176</td><td>-3.33e-05</td></tr>
<tr><td>9 Proposed Method</td><td>199</td><td>409.9177</td><td>409.9178</td><td>-1.31e-04</td><td>496.7119</td><td>496.7120</td><td>-1.03e-04</td></tr>
</table>

## Figure overlays

Red ring: a published dot the generator reproduces. Black `+`: the generated value, at the generated Predicted Value (horizontal) and True Value (vertical) positions on the page. Grey ring: a dot that is not reproduced (none here; `python make_overlays.py`).

![Figure 4: 1800 of 1800 points reproduced](overlays/figure_4_overlay.png)

Figure 4 of Li et al. 2026 (CC BY 4.0), with markers added.

![Figure 4, panel 1 (ARIMA), close-up: 200 of 200 points reproduced](overlays/figure_4_zoom_arima.png)

Figure 4 (panel 1) of Li et al. 2026 (CC BY 4.0), with markers added.

## Supporting observations

`python checks.py` prints all numbers below.

1. **Specific to this stream.** Of seeds 0-1999, only seed 42 puts panel 1's True Values within 1e-3 pt (median miss over seeds 0-199: 59.1 pt). Within seed 42, only stream position 0 fits panel 1; the nine panels sit at positions 0, 400, ..., 3200.
2. **Printed statistics do not describe the plotted points.** R² and RMSE recomputed from the plotted points with the paper's Eqs. 33 and 35 differ from those printed in every panel, e.g. ARIMA R² 0.7201 vs 0.7134 and RMSE 0.2457 vs 0.3045; Proposed Method R² 0.9318 vs 0.9416 and RMSE 0.1385 vs 0.1457. The printed values equal Table 5 in all nine panels. MAE from the points also differs from Table 5 (ARIMA 0.1941 vs 0.2187).
3. **Different true values in each panel.** The nine True Value sets are uncorrelated (pairwise r from -0.162 to 0.138) and no sample position has the same True Value in two panels (0 of 7,200 pairs). The paper says every model used "the exact same chronological data split" and was tested on the same test set. The paper does not say that the figure shows different subsamples.
4. **Implied variance of the target.** If R² = 1 - RMSE²/Var(y) and all methods share a test set, Table 5 should imply one Var(y). It implies 0.3061 to 0.3635 across the nine panels, rising with accuracy, while the plotted True Values have variance 0.2457 on average. Table 5 values are means over five runs, which may account for some spread.
5. **Sample size.** 200 points per panel; the paper's test set is 15% of 263,520 samples (39,528). The paper does not say how the 200 were chosen.

## Not explained

- Why the noise scale `s` takes these nine values, and how the panels came to use 400 draws each.
- Reproduction is to PDF coordinate precision, not bit-for-bit (differences up to 3e-4 pt, a few 32-bit float steps at these coordinates). The figure was re-processed by the publisher, so the exact path from data to coordinates is unknown.
- Whether the points come from the measured test set. The data are "available upon request", so they cannot be compared here. Possible explanations include an illustrative placeholder plot, or a plot of simulated predictions. None is stated in the paper.
- The legend markers, 95% CI ellipses and y = x lines were not examined. Figures 5-7 and the tables were not screened for generator output here.
- Table 5 values (means, SDs, MAPE) were not tested against any generator.

## Open checks

- Ask the authors for the data behind Figure 4 (not done; nobody has been contacted).
- Earlier versions (preprint, thesis, conference paper) of this work were not searched for; no web access was available for that.
- Whether other Figure 4-style panels by the same group use the same recipe.

## Status

- Found with `rngdetect` version 0.1.0 (PMC Open Access PDF figure screen, 2026-11-17).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.

The repository documents a reproducible numerical match and does not establish how or why the values entered the paper.

## About this reproduction

> This repository documents one paper. A short script reproduces values that the paper
> presents as data or results exactly from a standard random-number generator with a
> well-known seed. The scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the
> authors probably used that language), so you do not need to trust any detection tool: run
> them and compare the output with the published values.
>
> The match was replayed independently and reviewed against the paper's text. The scripts and
> this write-up were prepared with AI assistance (Claude Sonnet 5.5); `replay.py` fails unless every
> cell it reports as reproduced equals the published value, and any published cell that does
> not reproduce is listed under "Not explained".
>
> **Reading it.** A reproduced column shows that the published numbers equal a generator's
> output. It does not show how they got there. There can be innocent explanations, such as a
> placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
> anonymisation. The sections above state what the paper says about the values and what is
> still unexplained.

## Technical notes

- Stream: `numpy.random.RandomState(42)` (legacy MT19937), `normal(loc, scale, n)` = loc + scale x standard normal, two draws per polar pair, used in order, never reseeded. The detector's name for it is `numpy_legacy:normal:even`.
- "Published" means the centre of each blue marker's bounding box (page 22, drawing order); the first 200 per panel are data, the 201st is the legend symbol. Grid lines are the light grey lines; tick values come from the tick labels (the PDF text layer drops minus signs, so labels before `0.0` are negated).
- Tolerance: coordinates are 32-bit floats of 100-500 pt, with spacing 1.5e-5 to 3e-5 pt, after the publisher's processing. `replay.py` accepts 1e-3 pt. The detector's replay kit (below) counts values as reproduced at the printed precision with a tolerance of order 1e-8 pt, so it reports 1 of 1789; that is a statement about its tolerance, not a different finding. The kit has no axis map, so it also cannot use the round parameters above.
- `NOISE_SD` in `replay.py` is the least-squares fit rounded to 6 decimals; `checks.py` repeats the fit.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam0' | `np.random.seed(42)`, then `131.1321012182537 + -14.811984943129108 * np.random.standard_normal(200)` | — | 0–199 | 0 of 199 |
| F1B2 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam2' | `np.random.seed(42)`, then `134.96608378391542 + -13.506346255927939 * np.random.standard_normal(600)` | — | 400–599 | 0 of 198 |
| F1B3 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam3' | `np.random.seed(42)`, then `135.18417675061886 + -15.881298494837916 * np.random.standard_normal(1000)` | — | 800–999 | 0 of 199 |
| F1B4 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam4' | `np.random.seed(42)`, then `270.52679376797596 + -13.949613271368696 * np.random.standard_normal(1400)` | — | 1200–1399 | 1 of 198 |
| F1B5 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam5' | `np.random.seed(42)`, then `266.01793528649597 + -13.739114465595206 * np.random.standard_normal(1800)` | — | 1600–1799 | 0 of 200 |
| F1B6 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam6' | `np.random.seed(42)`, then `265.1651513297617 + -14.276203760008558 * np.random.standard_normal(2200)` | — | 2000–2199 | 0 of 199 |
| F1B7 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam7' | `np.random.seed(42)`, then `403.53147173549837 + -15.613350498883092 * np.random.standard_normal(2600)` | — | 2400–2599 | 0 of 200 |
| F1B8 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam8' | `np.random.seed(42)`, then `407.4180196975258 + -12.074445020423319 * np.random.standard_normal(3000)` | — | 2800–2999 | 0 of 198 |
| F1B9 | https://pmc-oa-opendata.s3.amazonaws.com/PMC13363717.1/PMC13363717.1.pdf [page 22], y 'p22-fam9' | `np.random.seed(42)`, then `403.3834467619934 + -16.158101819079253 * np.random.standard_normal(3400)` | — | 3200–3399 | 0 of 198 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **Normal draws** count standard-normal values (NumPy's legacy polar method, generated in pairs).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `Sensors-2026-PMC13363717-10.3390--s26134234-figure4-regression-scatter.csv` | the 1,800 marker positions of Figure 4 (PDF points) and their axis readings |
| `figure4_gridlines.csv`, `figure4_panels.csv` | labelled grid-line positions per panel and axis; panel titles with printed R² and RMSE |
| `table5_overall_performance.csv` | Table 5 of the paper, transcribed |
| `extract_figure4.py` | reads the CSVs above from the PDF (needs PyMuPDF and `sources/sensors-26-04234.pdf`) |
| `replay.py` | regenerates the points with NumPy; writes `compare.csv` |
| `checks.py` | the supporting observations |
| `compare.csv` | published, generated and difference per coordinate |
| `requirements.txt`, `.gitignore` | `numpy`; `sources/` is not committed |
| `make_overlays.py`, `overlays/` | the figure overlays above (PyMuPDF, matplotlib; reads `compare.csv` and `sources/sensors-26-04234.pdf`) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
python make_overlays.py           # optional: redraws overlays/ (needs the same PDF)
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Funding). "This research received no external funding."
