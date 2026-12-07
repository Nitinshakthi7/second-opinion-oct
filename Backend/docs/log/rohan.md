# Rohan — Part A, Baton 2

## Stage 1: Dataset registry and preprocessing (2026-12-07)

- Prepared `src/datasets.py` with eight MedMNIST datasets from Appendix A.
- `get_loaders` uses the official splits; only training is subsampled or augmented.
- Normalisation uses training pixels only. Using validation or test pixels to calculate statistics would leak information about held-out data into preprocessing.
- Training subsets are stratified using a fixed seed, so each class remains represented.
- Augmentation is conservative: no flips for OCT, retina, pneumonia or organ CT because orientation or anatomy may matter.
- Epoch budgets remain unset until Nitin measures GPU seconds per epoch.

**Validation status:** Python syntax check completed locally. MedMNIST downloads and loader integration NOT RUN in this environment. Repository push NOT DONE.

**Before handoff:** Run `python check_setup.py --name Rohan` in the team's Backend directory; run loader smoke tests and inspect outputs. Follow section 6A to complete the AI SESSION REPORT before committing.
