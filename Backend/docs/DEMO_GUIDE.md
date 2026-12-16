# Demo guide

## Before (on the demo laptop, Wi-Fi off)

Needed: this folder (`second-opinion-site`); next to it `second-opinion-runs\Backend` with the whole
`models\` folder (Screen 1 uses `cnn_residual_octmnist_seed0_frac1_size28`, Screen 3 needs each run's
`.pth` and `_probs.npz`) and `results\metrics.csv`; and `%USERPROFILE%\.medmnist\octmnist.npz`.

From `second-opinion-site\Backend` in PowerShell:

1. Offline check. It also builds the cache in `models\web_cache\` (a few minutes the first time).
   `python -m app.gate4_check --data "..\..\second-opinion-runs\Backend"`
   The last line must be `GATE 4 CHECK PASSED`.
2. Images (git-ignored, so create them on each laptop):
   `python -m app.demo_images --data "..\..\second-opinion-runs\Backend"`
3. Start: `python -m app --data "..\..\second-opinion-runs\Backend"` (add `--port 8001` if 8000 is busy).
   The app opens at http://127.0.0.1:8000/ and the landing page is `/landing.html`. Ctrl+C stops it.

## Images (folder `Backend\demo_images`)

Test images are used only to show examples, never to choose a model, epoch or threshold.
Every rule takes the first match in test-file order:
R1 first correct AUTO-REPORT of each class; R2 first with at most 1 of 5 neighbours agreeing;
R3 first misclassified AUTO-REPORT; R4 first misclassified DEFER.

| file | true | predicted | verdict | agree | nearest distance |
|---|---|---|---|---|---|
| 01_R1-CNV_test4.png | CNV | CNV | AUTO-REPORT | 5/5 | 2.522 |
| 02_R1-DME_test6.png | DME | DME | AUTO-REPORT | 5/5 | 1.270 |
| 03_R1-DRUSEN_test15.png | DRUSEN | DRUSEN | AUTO-REPORT | 5/5 | 1.514 |
| 04_R1-NORMAL_test0.png | NORMAL | NORMAL | AUTO-REPORT | 5/5 | 2.211 |
| 05_R2-disagree_test30.png | DRUSEN | CNV | DEFER TO CLINICIAN | 1/5 | 1.705 |
| 06_R3-wrong-auto_test16.png | DRUSEN | CNV | AUTO-REPORT | 5/5 | 2.256 |
| 07_R4-caught_test19.png | DRUSEN | CNV | DEFER TO CLINICIAN | 5/5 | 1.719 |

Tiles with the same images: Case 01 = test 4 (CNV), Case 03 = test 6 (DME), Case 07 = test 0 (NORMAL).

## Click order

Leave "Hide labels until reveal" ticked. For every tile or upload: **Show five cases**, then
**Report** or **Defer**, and the verdict appears. Uploads do not show the dataset label; use the table.

### Slot 16-24 (Single case)

| Click | Say |
|---|---|
| Tile Case 01 | "One scan goes in; the model scores four classes. The scores are not calibrated." |
| Show five cases | "The five most similar training scans and their true labels. Similarity, not proof." |
| Report or Defer | "The rule auto-reports only if the margin is high enough and at least 3 of 5 agree." |

### Slot 16-24, continued (Triage)

| Click | Say |
|---|---|
| Triage tab, then Start | "These are the cases the model deferred. Arrivals are simulated; the least sure go first." |
| Next promotion | "This case waited 30 ticks, so the ageing rule moved it to the front. Without that rule, the cases the model is sure about, even when it is wrong, wait longest." |
| View summary | "Urgent cases are read earlier on average. The longest wait is the same as first-come-first-served, though some routine cases wait longer." |

### Slot 24-30 (Benchmark)

| Click | Say |
|---|---|
| Benchmark tab | "Every cell is a mean over three seeds, on the official split." |
| `cnn_residual` x `octmnist` cell | "This is that model's confusion matrix, seed 0." |
| Scroll to the matrix, drusen row | "Drusen recall is low: many drusen scans are called CNV." |

### Slot 38-45 (Single case, then Benchmark)

| Click | Say |
|---|---|
| Tile Case 03, then tile Case 07 | "Two correct answers that the rule lets through." |
| Upload `03_R1-DRUSEN_test15.png` | "The model can get drusen right too." |
| Upload `05_R2-disagree_test30.png` | "Best single moment: the neighbours disagree, so it defers. The truth is drusen." |
| Upload `06_R3-wrong-auto_test16.png` | "Wrong, and still auto-reported. Abstention is not a safety guarantee." |
| Upload `07_R4-caught_test19.png` | "Wrong again, but the margin is just under the threshold, so it defers." |
| Tile Blank square, then Random noise | "The site says 'Not a retina OCT scan' and gives no eye result. The reason shows what the eye model alone would have guessed, because it has no 'none of these'. The check is simple picture matching, not the model." |
| (say after the noise tile) | "Trained on 28×28 images of 4 classes. About 77% right on the test split inside that world; outside it, it is guessing." |
| Benchmark: Rank by = Balanced accuracy, Dataset = `dermamnist` | "Our hardest dataset: even the best model, cnn_residual, has mean balanced accuracy 0.5765." |

## Limitations (say these before anyone asks)

> **The limitations section is not optional.** Write it yourselves before anyone asks: 28×28 destroys clinically relevant detail; these are educational prototypes, not validated for clinical use; retrieved neighbours show similarity, not causation; the neighbour "second opinion" shares the model's own backbone so it is not statistically independent; softmax confidence is not calibrated; the triage simulation is synthetic; results come from the official splits with three seeds, so they describe those splits and not a distribution over splits.

Also: Grad-CAM is not proof. The triage queue holds the test cases the model defers on its margin; the arrivals are simulated. The threshold (85% of validation cases answered) and the 3 of 5 rule are provisional.

> **Claims we never make:** that the system diagnoses, detects or screens for disease; that it is better than a clinician; that it is ready for a clinic; that the retrieved cases prove the model's reasoning; that abstention is a safety guarantee.

## Do not click or point at

- The film after 1:05: it shows "case 17 promoted after 40 steps" and "No results yet, Macro F1 X.XX ± X.XX".
  The same placeholder lines are under "Read the film as text" on the landing page.
- The "Disagreement" and "Agreement" guided examples as if they were real: they are illustrations.
- "Test the rule" sliders on images you have not tried: the slider moves in steps of 0.1% and can say
  Defer on a case that was auto-reported.
- "Practice data" on the Benchmark tab: those scores are simulated.
