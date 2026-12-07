"""Check that the setup works. Run from Backend/:  python check_setup.py

Prints ONE line: SETUP OK | ...  or  SETUP FAIL | reason (exit code 1).
"""
import platform
import sys

import torch
from medmnist import BreastMNIST

from src.utils import DATA_DIR, get_device

try:
    DATA_DIR.mkdir(parents=True, exist_ok=True)  # medmnist needs the folder to exist
    # Smallest download: BreastMNIST, 28x28 pictures, test split only.
    BreastMNIST(split="test", download=True, root=str(DATA_DIR), size=28)
    _, label = get_device()
    print(
        f"SETUP OK | python {platform.python_version()} | torch {torch.__version__} "
        f"| cuda {torch.cuda.is_available()} | device {label} | data BreastMNIST OK"
    )
except Exception as error:  # any failure (no internet, no disk space, ...)
    print(f"SETUP FAIL | {error}")
    sys.exit(1)
