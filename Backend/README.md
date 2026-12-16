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

## Training control window

Double-click `control_window.bat` (or run `python -m src.control`). It runs the grid in `grid.json` (same keys as `python -m src.run_grid`: `models`, `datasets`, `seeds`, and optionally `epochs`), for example:

```
{"models": ["cnn_small", "resnet18"], "datasets": ["octmnist"], "seeds": [0, 1, 2]}
```

- **Start**: runs every cell that is not in `results/metrics.csv` yet. A paused or cut-off run continues from its last finished epoch, with the same result as if it never stopped.
- **Pause**: finishes the current epoch (up to about 1.5 min), saves, and ends training. Wait for "paused: safe to close" before shutting the laptop.
- **Stop**: ends training at once. Only the unfinished epoch is lost.
- Sleep, hibernate, a crash or a flat battery count as Stop: open the window and press Start again.
- Training refuses to start without a GPU (on battery the laptop GPU can be off). Plug in the charger, or tick "Allow CPU" for a slow CPU run (its rows say `cpu`).
- `control_window.bat` sets `DEVICE_LABEL=RTX3050-laptop` (unless it is already set), so GPU rows match the earlier ones. With `python -m src.control`, set it yourself first.

While a run is unfinished, `models/<run>.resume.pt` holds its last finished epoch. It is deleted when the run's row is written. Only the CSV marks a run as done.

## Team

| Member | GitHub | Parts |
|---|---|---|
| Nitin M | Nitinshakthi7 | D |
| Rohan S | rohans-oss | A |
| Manoj C | MANOFHATERS | B |

Only Nitin trains models (GPU). Rohan and Manoj write code and run CPU smoke tests only.

Who does what, with status: [docs/TEAM_TASKS.md](docs/TEAM_TASKS.md)
