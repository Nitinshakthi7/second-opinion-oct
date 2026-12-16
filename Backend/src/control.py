"""Control window for the training grid: Start, Pause, Stop and progress.

Open it by double-clicking Backend/control_window.bat, or from Backend/:
    python -m src.control [grid.json]
It runs the grid of a JSON file (the run_grid keys: models, datasets, seeds,
and optionally fraction, size, epochs) in a second process and shows that
process's output. Default file: Backend/grid.json.

- Start: runs every cell that is not in the results file yet. A run that was
  paused or cut off continues from its last finished epoch, with the same
  result as if it never stopped (models/<stem>.resume.pt, see train.py).
- Pause: the current epoch finishes, everything is saved, training ends.
- Stop: training ends at once; only the unfinished epoch is lost.
- Sleep, hibernate, a crash or a flat battery count as Stop.
Training refuses to start without a GPU unless "Allow CPU" is ticked.
"""
import csv
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import torch

from src import train as engine
from src.datasets import DATASETS
from src.run_grid import cell_key, done_keys, load_config, run_grid
from src.utils import REPO_DIR, get_device

RUN_LINE = re.compile(r"^\[(\d+)/(\d+)\] run +(\S+) (\S+) seed (\d+)")
EPOCH_LINE = re.compile(r"\] epoch (\d+)/(\d+) lr (\S+) loss \S+ val_acc (\S+)( \*)?$")
RESUME_LINE = re.compile(r"\] resuming after epoch (\d+) \(best epoch (\d+)\)")


def new_status():
    """What the window shows about the worker. Filled by update_status()."""
    return {"run": "", "epoch": 0, "max_epoch": 0, "lr": "", "val_acc": "",
            "best_epoch": 0, "no_gain": 0, "sec_per_epoch": None,
            "last_time": None, "device": "", "state": "idle"}


def update_status(status, line, now):
    """Read one output line of the worker into `status` (no GUI code here)."""
    if line.startswith("device: "):
        status["device"] = line[len("device: "):]
    elif line.startswith(("refused:", "grid done:")):
        status["state"] = line
    elif " paused after epoch " in line:
        status["state"] = "paused: safe to close; press Start to continue"
    elif match := RUN_LINE.match(line):
        status.update(run=f"{match[3]} {match[4]} seed {match[5]}", epoch=0,
                      max_epoch=0, best_epoch=0, no_gain=0, last_time=None,
                      sec_per_epoch=None)   # the first epoch includes loading
    elif match := RESUME_LINE.search(line):
        status.update(epoch=int(match[1]), best_epoch=int(match[2]))
    elif match := EPOCH_LINE.search(line):
        epoch, total = int(match[1]), int(match[2])
        if status["last_time"] is not None:
            status["sec_per_epoch"] = now - status["last_time"]
        if match[5]:
            status["best_epoch"] = epoch
        # the same count as train(): only epochs after the first lr drop
        first_drop = max(1, int(total * engine.LR_DROP_AT[0]))
        status.update(epoch=epoch, max_epoch=total, lr=match[3],
                      val_acc=match[4], last_time=now,
                      no_gain=max(0, epoch - max(status["best_epoch"], first_drop)))


def grid_left(cells):
    """(seconds, untimed) still needed by the cells not done yet.

    A model's speed is the train_seconds of its finished runs in metrics.csv
    over the training images of those runs, so early stops, pauses and
    start-up are already in it and a tiny dataset barely counts. A cell left
    takes that speed times its own training images. `untimed` counts the
    cells whose model (at that image size) has no finished run yet.
    """
    # ponytail: one speed per model for every dataset, and the current run
    # counts in full; use a per-dataset speed if the figure turns out off.
    seconds, images = {}, {}
    if os.path.exists(engine.METRICS_CSV):
        with open(engine.METRICS_CSV, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    key = (row["model"], int(row["size"]))
                    n = DATASETS[row["dataset"]]["sizes"]["train"] * float(row["fraction"])
                    run_seconds = float(row["train_seconds"])
                except (KeyError, TypeError, ValueError):
                    continue            # a half-written row or an unknown dataset
                seconds[key] = seconds.get(key, 0.0) + run_seconds
                images[key] = images.get(key, 0.0) + n
    done = done_keys(engine.METRICS_CSV) | done_keys(engine.ABLATIONS_CSV)
    total, untimed = 0.0, 0
    for cell in cells:
        if cell_key(cell) in done:
            continue
        key = (cell["model"], int(cell.get("size", 28)))
        if images.get(key) and cell["dataset"] in DATASETS:
            n = DATASETS[cell["dataset"]]["sizes"]["train"] * float(cell.get("fraction", 1.0))
            total += seconds[key] / images[key] * n
        else:
            untimed += 1
    return total, untimed


def eta_text(status, left):
    """Time left: this run if it uses its whole budget, and the grid from
    grid_left() (seconds, cells with no timed run of their model yet)."""
    sec, total = status["sec_per_epoch"], status["max_epoch"]
    run = "this run: shown after two epochs"
    if sec and total:
        run = (f"this run at most {sec * (total - status['epoch']) / 3600:.1f} h "
               f"({sec:.0f} s per epoch)")
    seconds, untimed = left
    if untimed and not seconds:
        return f"Time left: {run}, grid: shown after the first finished run"
    grid = f"grid about {seconds / 3600:.1f} h"
    if untimed:
        grid += f" + {untimed} runs not timed yet"
    return f"Time left: {run}, {grid}"


def count_done(cells):
    """How many cells already have their row in metrics.csv or ablations.csv."""
    done = done_keys(engine.METRICS_CSV) | done_keys(engine.ABLATIONS_CSV)
    return sum(cell_key(cell) in done for cell in cells)


def worker(config_path, allow_cpu=False):
    """The training process the window starts. Returns its exit code."""
    device, _ = get_device()
    if device.type != "cuda" and allow_cpu:
        os.environ.pop("DEVICE_LABEL", None)   # a CPU run must not carry a GPU label
    name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"device: {name} (rows say {get_device()[1]})", flush=True)
    if device.type != "cuda" and not allow_cpu:
        print("refused: no GPU visible (on battery the GPU can be off). Plug in "
              "the charger and press Start, or tick Allow CPU.", flush=True)
        return 3
    cells, epochs = load_config(config_path)
    try:
        run_grid(cells, epochs=epochs)
    except engine.Paused:
        pass        # train() has saved the run and said so
    return 0


class Window:
    """The control window. All training happens in a second process."""

    def __init__(self, root, config_path):
        self.root, self.proc, self.closing = root, None, False
        self.lines = queue.Queue()
        self.status, self.cells, self.done = new_status(), [], 0
        root.title("Training control")
        self.config = tk.StringVar(value=str(config_path))
        self.allow_cpu = tk.BooleanVar(value=False)
        self.info = tk.StringVar()
        frame = ttk.Frame(root, padding=8)
        frame.pack(fill="both", expand=True)
        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Label(top, text="Grid file:").pack(side="left")
        ttk.Entry(top, textvariable=self.config, width=60).pack(
            side="left", fill="x", expand=True)
        ttk.Button(top, text="Browse", command=self.browse).pack(side="left")
        ttk.Label(frame, textvariable=self.info, justify="left").pack(anchor="w", pady=6)
        self.bar = ttk.Progressbar(frame, length=500)
        self.bar.pack(fill="x")
        buttons = ttk.Frame(frame)
        buttons.pack(fill="x", pady=6)
        self.start_button = ttk.Button(buttons, text="Start", command=self.start)
        self.pause_button = ttk.Button(buttons, text="Pause", command=self.pause)
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop)
        for button in (self.start_button, self.pause_button, self.stop_button):
            button.pack(side="left", padx=2)
        ttk.Checkbutton(buttons, text="Allow CPU (slow)",
                        variable=self.allow_cpu).pack(side="left", padx=8)
        self.log = tk.Text(frame, height=12, width=100, state="disabled")
        self.log.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.load_cells()
        self.set_running(False)
        self.show()
        root.after(500, self.poll)

    def browse(self):
        path = filedialog.askopenfilename(initialdir=REPO_DIR,
                                          filetypes=[("Grid file", "*.json")])
        if path:
            self.config.set(path)
            self.load_cells()
            self.show()

    def load_cells(self):
        """Read the grid file. False (and a message) if it cannot be read."""
        try:
            self.cells, _ = load_config(self.config.get())
        except (OSError, ValueError, KeyError) as error:
            self.cells, self.done, self.left = [], 0, (0.0, 0)
            self.status["state"] = f"cannot read grid file: {error}"
            return False
        self.done, self.left = count_done(self.cells), grid_left(self.cells)
        return True

    def set_running(self, running):
        self.start_button.config(state="disabled" if running else "normal")
        for button in (self.pause_button, self.stop_button):
            button.config(state="normal" if running else "disabled")

    def start(self):
        if not self.load_cells():
            self.show()
            return
        (engine.MODELS_DIR / engine.PAUSE_FILE_NAME).unlink(missing_ok=True)
        command = [sys.executable, "-u", "-m", "src.control", "--worker",
                   self.config.get()]
        if self.allow_cpu.get():
            command.append("--allow-cpu")
        self.proc = subprocess.Popen(
            command, cwd=REPO_DIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        threading.Thread(target=self.read_output, args=(self.proc,),
                         daemon=True).start()
        self.status = new_status()
        self.status["state"] = "running"
        self.set_running(True)

    def read_output(self, proc):
        # Runs in a thread and only hands lines over; poll() shows them.
        for line in proc.stdout:
            self.lines.put(line.rstrip())
        self.lines.put(None)        # the worker has ended

    def pause(self):
        engine.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        (engine.MODELS_DIR / engine.PAUSE_FILE_NAME).touch()
        self.pause_button.config(state="disabled")
        self.status["state"] = "pausing: finishing the current epoch..."
        self.show()

    def stop(self):
        if messagebox.askokcancel("Stop", "Stop now? The unfinished epoch is lost."):
            self.proc.terminate()

    def close(self):
        if self.proc is None:
            self.root.destroy()
        elif messagebox.askokcancel("Training is running",
                                    "Pause after the current epoch and close "
                                    "the window then?"):
            self.closing = True
            self.pause()

    def finished(self):
        code = self.proc.wait()
        self.proc = None
        self.set_running(False)
        (engine.MODELS_DIR / engine.PAUSE_FILE_NAME).unlink(missing_ok=True)
        self.done, self.left = count_done(self.cells), grid_left(self.cells)
        if self.status["state"].startswith(("running", "pausing")):
            self.status["state"] = f"stopped (exit code {code}): press Start to continue"

    def poll(self):
        while not self.lines.empty():
            line = self.lines.get()
            if line is None:
                self.finished()
                if self.closing:
                    self.root.destroy()
                    return
                continue
            update_status(self.status, line, time.monotonic())
            self.log.config(state="normal")
            self.log.insert("end", line + "\n")
            self.log.delete("1.0", "end-500l")      # keep the last 500 lines
            self.log.see("end")
            self.log.config(state="disabled")
            if RUN_LINE.match(line):
                self.done, self.left = count_done(self.cells), grid_left(self.cells)
        self.show()
        self.root.after(500, self.poll)

    def show(self):
        s, total = self.status, len(self.cells)
        self.info.set("\n".join([
            f"Runs done: {self.done} of {total}",
            f"Current run: {s['run'] or '-'}",
            f"Epoch {s['epoch']} of {s['max_epoch']} (maximum)   "
            f"lr {s['lr'] or '-'}   val acc {s['val_acc'] or '-'}",
            f"Best epoch {s['best_epoch']}   epochs without gain {s['no_gain']}",
            eta_text(s, self.left),
            f"Device: {s['device'] or 'shown after Start'}",
            f"State: {s['state']}"]))
        self.bar.config(maximum=max(1, total), value=self.done)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--worker"]:
        return worker(argv[1], allow_cpu="--allow-cpu" in argv)
    root = tk.Tk()
    Window(root, argv[0] if argv else REPO_DIR / "grid.json")
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
