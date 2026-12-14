# Class imbalance experiment (written before any class-weighted run)

## Problem
The OCTMNIST train split is imbalanced (CNV 33484, DME 10213, DRUSEN 7754,
NORMAL 46026) but the test split has 250 images per class. Models trained with
plain cross-entropy lean towards NORMAL and CNV. The team plan says a fix for
imbalance is applied to every dataset or to none.

## Hypotheses
H1. On OCTMNIST, cnn_residual with class-weighted cross-entropy (w_k = N/(K n_k),
train counts) gets a higher mean test balanced accuracy over seeds 0,1,2 than
plain cross-entropy (0.771). The gap is larger than the seed standard deviation,
and DRUSEN recall rises above 33%. Accuracy on the imbalanced val split may drop.

H2. On the near-balanced datasets the change stays inside seed spread.

Already observed (not a prediction): post-hoc logit adjustment (tau = 1, train
prior) was tried on the saved probabilities before this document. It raised
OCTMNIST test balanced accuracy for all 6 models (cnn_residual .771 to .792,
DRUSEN recall 33% to 41%). Test numbers were seen at that time, so this is
reported as an observation, not as a tested hypothesis.

## Method
- Fix B, no retraining: divide each saved probability by the class share in the
  train split and renormalise (tau = 1, not tuned). All 6 models, 7 datasets.
- Fix A, retraining: class weights w_k = N/(K n_k) from train labels only.
  Everything else keeps the team settings. The best epoch still uses val accuracy.
- Scope of Fix A: cnn_residual, all 7 datasets, seeds 0,1,2, OCTMNIST first
  (`grid_class_weighted.json`). Rows go to `results/ablations.csv`.
- Table and chart: `python -m src.imbalance_report` from Backend/.

## Reported whatever happens
- All 3 seeds per cell, mean and std, with plain, Fix B and Fix A side by side.
- Accuracy, AUC, macro-F1, balanced accuracy and per-class recall.
- Failed or worse runs stay in. If Fix A does not beat Fix B, or does not beat
  the seed spread, the report says so in one sentence.

## Disclosures
- Test numbers were seen when Fix B was first tried.
- The best epoch is chosen by val accuracy, and val is imbalanced, so weighted
  runs may be disadvantaged.
- Softmax outputs are not calibrated probabilities.

## Results

All numbers are test-split results from `results/imbalance.csv`, shown as mean ± std over seeds 0, 1, 2 (sample std). plain = normal cross-entropy, logit_adjust = Fix B, class_weighted = Fix A.

### Verdicts

- **H1 is not supported.** On OCTMNIST, class weighting moved cnn_residual balanced accuracy from 0.771 to 0.776 (+0.005). This gain is smaller than the seed std (plain 0.010, class_weighted 0.017). DRUSEN recall barely moved, from 33.5% to 36.1%: it is above 33%, but the rise is inside the seed spread.
- Fix A does not beat Fix B on OCTMNIST (0.776 against 0.792) and does not beat the seed spread over plain.
- **H2.** The hypothesis did not list the near-balanced datasets, so all six datasets other than OCTMNIST are checked. "Inside seed spread" means the change in the mean is no bigger than the larger of the two seed stds. On balanced accuracy the change is inside the spread for PneumoniaMNIST, BloodMNIST, BreastMNIST, PathMNIST, OrganAMNIST. It is outside for DermaMNIST, which is the most imbalanced of these datasets, so it is not a near-balanced case.
- H2 on the other metrics, for those five datasets: all changes are inside the spread except this: PneumoniaMNIST AUC went from 0.975 to 0.971.
- **H3** (the "Already observed" logit adjustment result above) stays an observation, not a tested hypothesis.

| Dataset | plain | class_weighted | change in balanced accuracy | inside seed spread |
|---|---|---|---|---|
| PneumoniaMNIST | 0.823 ± 0.007 | 0.819 ± 0.020 | -0.005 | yes |
| DermaMNIST | 0.576 ± 0.038 | 0.642 ± 0.006 | +0.065 | no |
| BloodMNIST | 0.969 ± 0.002 | 0.968 ± 0.001 | -0.001 | yes |
| BreastMNIST | 0.791 ± 0.019 | 0.830 ± 0.057 | +0.039 | yes |
| PathMNIST | 0.885 ± 0.008 | 0.882 ± 0.015 | -0.003 | yes |
| OrganAMNIST | 0.932 ± 0.004 | 0.932 ± 0.008 | -0.000 | yes |

### Other findings

- DermaMNIST: class weighting raised balanced accuracy from 0.576 to 0.642, more than the seed spread. Its accuracy went down, from 0.781 to 0.762.
- BreastMNIST: the gain in balanced accuracy (0.791 to 0.830) is inside its spread.
- Logit adjustment can lower plain accuracy: on DermaMNIST it went from 0.781 to 0.765.

### cnn_residual on all 7 datasets

| Dataset | Method | Balanced accuracy | Accuracy | Macro-F1 | AUC |
|---|---|---|---|---|---|
| OCTMNIST | plain | 0.771 ± 0.010 | 0.771 ± 0.010 | 0.748 ± 0.012 | 0.959 ± 0.002 |
| OCTMNIST | logit_adjust | 0.792 ± 0.005 | 0.792 ± 0.005 | 0.775 ± 0.007 | 0.959 ± 0.002 |
| OCTMNIST | class_weighted | 0.776 ± 0.017 | 0.776 ± 0.017 | 0.756 ± 0.018 | 0.958 ± 0.001 |
| PneumoniaMNIST | plain | 0.823 ± 0.007 | 0.866 ± 0.005 | 0.844 ± 0.007 | 0.975 ± 0.001 |
| PneumoniaMNIST | logit_adjust | 0.839 ± 0.008 | 0.879 ± 0.006 | 0.860 ± 0.008 | 0.975 ± 0.001 |
| PneumoniaMNIST | class_weighted | 0.819 ± 0.020 | 0.863 ± 0.015 | 0.839 ± 0.020 | 0.971 ± 0.001 |
| DermaMNIST | plain | 0.576 ± 0.038 | 0.781 ± 0.004 | 0.602 ± 0.030 | 0.935 ± 0.004 |
| DermaMNIST | logit_adjust | 0.639 ± 0.030 | 0.765 ± 0.005 | 0.593 ± 0.026 | 0.932 ± 0.003 |
| DermaMNIST | class_weighted | 0.642 ± 0.006 | 0.762 ± 0.009 | 0.624 ± 0.012 | 0.933 ± 0.004 |
| BloodMNIST | plain | 0.969 ± 0.002 | 0.972 ± 0.002 | 0.970 ± 0.003 | 0.999 ± 0.000 |
| BloodMNIST | logit_adjust | 0.971 ± 0.003 | 0.972 ± 0.003 | 0.970 ± 0.003 | 0.999 ± 0.000 |
| BloodMNIST | class_weighted | 0.968 ± 0.001 | 0.970 ± 0.001 | 0.968 ± 0.001 | 0.998 ± 0.000 |
| BreastMNIST | plain | 0.791 ± 0.019 | 0.848 ± 0.010 | 0.800 ± 0.015 | 0.912 ± 0.018 |
| BreastMNIST | logit_adjust | 0.817 ± 0.019 | 0.857 ± 0.016 | 0.818 ± 0.020 | 0.912 ± 0.018 |
| BreastMNIST | class_weighted | 0.830 ± 0.057 | 0.846 ± 0.046 | 0.814 ± 0.055 | 0.894 ± 0.027 |
| PathMNIST | plain | 0.885 ± 0.008 | 0.904 ± 0.010 | 0.880 ± 0.010 | 0.987 ± 0.002 |
| PathMNIST | logit_adjust | 0.887 ± 0.008 | 0.905 ± 0.009 | 0.882 ± 0.010 | 0.987 ± 0.002 |
| PathMNIST | class_weighted | 0.882 ± 0.015 | 0.901 ± 0.021 | 0.877 ± 0.018 | 0.984 ± 0.004 |
| OrganAMNIST | plain | 0.932 ± 0.004 | 0.936 ± 0.002 | 0.934 ± 0.003 | 0.997 ± 0.000 |
| OrganAMNIST | logit_adjust | 0.935 ± 0.005 | 0.936 ± 0.003 | 0.933 ± 0.005 | 0.997 ± 0.000 |
| OrganAMNIST | class_weighted | 0.932 ± 0.008 | 0.935 ± 0.007 | 0.932 ± 0.006 | 0.997 ± 0.001 |

### OCTMNIST recall per class (cnn_residual)

| Method | CNV | DME | DRUSEN | NORMAL |
|---|---|---|---|---|
| plain | 99.1% ± 0.6% | 81.5% ± 0.2% | 33.5% ± 3.1% | 94.4% ± 0.7% |
| logit_adjust | 98.7% ± 0.2% | 85.2% ± 0.8% | 40.7% ± 3.1% | 92.1% ± 1.7% |
| class_weighted | 98.4% ± 0.8% | 82.7% ± 3.6% | 36.1% ± 2.4% | 93.1% ± 1.7% |

### Logit adjustment on OCTMNIST, all 6 models (balanced accuracy)

| Model | plain | logit_adjust |
|---|---|---|
| cnn_deep | 0.742 ± 0.016 | 0.753 ± 0.015 |
| cnn_residual | 0.771 ± 0.010 | 0.792 ± 0.005 |
| cnn_small | 0.739 ± 0.012 | 0.769 ± 0.004 |
| efficientnet_b0 | 0.746 ± 0.013 | 0.769 ± 0.005 |
| mobilenet_v2 | 0.734 ± 0.010 | 0.748 ± 0.008 |
| resnet18 | 0.757 ± 0.006 | 0.766 ± 0.003 |

### Disclosures

- Test numbers were seen when logit adjustment was first tried.
- The best epoch is still picked by validation accuracy, on an imbalanced validation split.
- Softmax confidence is not calibrated.
- 1349 OCTMNIST validation images are exact copies of training images, and 5 BloodMNIST and 1 BreastMNIST test images also appear in training (measured separately).

### Figure

[Balanced accuracy and OCTMNIST recall, before and after](../results/figures/imbalance_before_after.png)
