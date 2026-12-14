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

## Run the website

Second Opinion runs locally. The introduction uses WebGL when available, with a CPU fallback. The demos use simulated predictions, neighbours and triage, labelled **STUB DATA**. Grad-CAM is unavailable in this version. See `app/` for the server and `../frontend/` for the pages.

1. Install the requirements (this adds `fastapi` and `uvicorn`). Do this while you still have internet; the demo laptop needs them too:

   ```
   pip install -r requirements.txt
   ```

2. Start the server from the `Backend/` folder, then open the [interactive introduction](http://127.0.0.1:8000/landing.html) in a browser.

   ```
   python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

3. Check it without a server or internet:

   ```
   python -m app.test_website
   ```

   You should see `website self-check OK`.

   For the benchmark calculations, run `node --test tests/benchmark.mjs` from the project root with Node 24. The site itself runs without Node.

### Demo walkthrough

- [Single case](http://127.0.0.1:8000/#single) — Try **Disagreement** and **Agreement**, or choose a scan with labels hidden. Inspect five neighbours, vote, reveal the reference label if available, then adjust the minimum score gap and agreement. The recorded verdict stays visible.
- [Triage](http://127.0.0.1:8000/#triage) — Follow one case, jump to a promotion and step back. The summary compares waits in both queues. Select either wait bar to return to the corresponding service tick.
- [Benchmark](http://127.0.0.1:8000/#bench) — Choose **Practice data** for a synthetic example. Pin two models, change the metric and inspect one cell. CSV exports the selected metric across datasets. JSON includes seed values and selected details. Practice data stays in the browser and all exports identify their source.

Where things are read from:

- Pictures: `data/octmnist.npz`, or else `~/.medmnist/octmnist.npz`. The website never downloads anything. If neither file exists it uses fake grey pictures, and `/api/health` shows `"data_source": "synthetic"`.
- Weights (later): `models/*.pth`. That folder is git-ignored, so copy the final weights there by hand.
- Saved runs use `results/metrics.csv` with size 28 and fraction 1.0. For repeated seeds, the latest row wins. Each cell shows the mean and, when available, the sample standard deviation.
- An optional `results/confusion/{model}__{dataset}.json` supplies a single seed's `classes`, `seed` and `matrix` (true labels in rows, predictions in columns). Its optional `risk_coverage` array takes objects with `threshold`, `coverage` and `risk` as numbers. Supply evaluated points at thresholds chosen on validation data. Coverage and risk are fractions. Missing details stay unavailable.

## Team

| Member | GitHub | Parts |
|---|---|---|
| Nitin M | Nitinshakthi7 | D |
| Rohan | username TBD | TBD |
| Manoj | username TBD | TBD |

Only Nitin trains models (GPU). Rohan and Manoj write code and run CPU smoke tests only.

Who does what, with status: [docs/TEAM_TASKS.md](docs/TEAM_TASKS.md)
