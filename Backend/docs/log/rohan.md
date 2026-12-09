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


## AI Session Report — Part A (Baton 2)

Date: 2026-12-07
AI tool: ChatGPT (OpenAI; original model not verified)

### Work completed
- Created `src/datasets.py` for eight MedMNIST datasets.
- Implemented dataset loaders, training-only normalization and stratified sampling.
- Created `notebooks/01_data_eda.ipynb`.
- Tested the dataset loader and EDA notebook.
- Pushed and merged Part A into GitHub.

### AI assistance
ChatGPT helped write the dataset loader, EDA notebook and code explanations.

### What I changed
i corrected notebook errors

### What I checked
I ran the dataset loader, EDA notebook, evaluation tests, Grad-CAM, occlusion testing and t-SNE. I also checked the GitHub commits and pull requests.

### What I need to understand
i need more explination about occlusion testing

### Verification
The AI did not independently run the code on my laptop. I ran the tests locally.

Pull Request: https://github.com/Nitinshakthi7/second-opinion-oct/pull/2


## AI Session Report — Part E (Baton 5)

Date: 2026-12-07
AI tool: ChatGPT (OpenAI; original model not verified)

### Work completed
- Created `src/evaluate.py` for accuracy, Macro-F1 and confusion matrix.
- Implemented misclassification analysis.
- Created `src/gradcam.py` for Grad-CAM heatmaps.
- Created `src/occlusion.py` for occlusion testing.
- Created `src/visualize_tsne.py` for t-SNE visualization.
- Created `notebooks/04_evaluation_and_explainability.ipynb`.
- Tested the functions using sample data and an untrained CNN.
- Pushed and merged the initial Part E implementation into GitHub.

### AI assistance
ChatGPT helped write the evaluation and explainability code, notebook and explanations.

### What I changed
i corrected notebook errors

### What I checked
I ran the dataset loader, EDA notebook, evaluation tests, Grad-CAM, occlusion testing and t-SNE. I also checked the GitHub commits and pull requests.

### What I need to understand
i need more explination about occlusion testing

### Verification
The AI did not independently execute the code on my laptop.

### Remaining work
- Obtain the trained CNN from teammates.
- Run evaluation on real OCTMNIST test images.
- Generate final Grad-CAM, occlusion and t-SNE results.
- Update the notebook with actual model results.

Pull Request: https://github.com/Nitinshakthi7/second-opinion-oct/pull/3
