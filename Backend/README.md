# Second Opinion (OCT)

Small deep-learning project on medical images (MedMNIST), trained from scratch with no pretrained weights.

## Setup

Run every command inside the `Backend/` folder.

1. Install PyTorch first, using the official selector on pytorch.org ("Get Started" page). Pick the build that matches your machine (CPU or CUDA).
2. Install the rest:

   ```
   pip install -r requirements.txt
   ```

3. Check that everything works:

   ```
   python check_setup.py
   ```

   You should see one line starting with `SETUP OK`. The first run downloads a small dataset (BreastMNIST, test split) into `data/`. That folder is git-ignored.

Optional: set the environment variable `DEVICE_LABEL` (for example `RTX3050-laptop`) to choose the device name written into `results/metrics.csv`.

Shared helpers live in `src/utils.py`. Self-check: `python -m src.utils`.

## Team

| Member | GitHub | Parts |
|---|---|---|
| Nitin M | Nitinshakthi7 | D |
| Rohan | username TBD | TBD |
| Manoj | username TBD | TBD |

Only Nitin trains models (GPU). Rohan and Manoj write code and run CPU smoke tests only.

Who does what, with status: [docs/TEAM_TASKS.md](docs/TEAM_TASKS.md)
