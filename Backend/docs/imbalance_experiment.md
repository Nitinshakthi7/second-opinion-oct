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
