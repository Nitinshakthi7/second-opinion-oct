"""MedMNIST dataset registry and reproducible data loaders (Part A, Baton 2)."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from medmnist import INFO
import medmnist

# Official split sizes from the team plan.
_SPECS = {
    "octmnist": (97477, 10832, 1000),
    "retinamnist": (1080, 120, 400),
    "pneumoniamnist": (4708, 524, 624),
    "dermamnist": (7007, 1003, 2005),
    "bloodmnist": (11959, 1712, 3421),
    "breastmnist": (546, 78, 156),
    "pathmnist": (89996, 10004, 7180),
    "organamnist": (34581, 6491, 17778),
}

DATASETS = {
    name: {
        "flag": name,
        "channels": INFO[name]["n_channels"],
        "classes": len(INFO[name]["label"]),
        "task": INFO[name]["task"],
        "sizes": dict(zip(("train", "val", "test"), sizes)),
        "mean": None,
        "std": None,
        "epoch_budget": 100,   # most epochs per run; early stopping can end it sooner
    }
    for name, sizes in _SPECS.items()
}

# Conservative choices: do not mirror OCT, retinal fundus, or chest radiographs.
# For microscopy/skin/pathology images, horizontal flips are label-safe here.
_FLIP_SAFE = {"bloodmnist", "dermamnist", "pathmnist", "breastmnist"}


def augment(dataset_name):
    """Training-only augmentation; avoid changing anatomical laterality."""
    return [transforms.RandomHorizontalFlip()] if dataset_name in _FLIP_SAFE else []


def _raw_dataset(name, split, size):
    info = INFO[name]
    cls = getattr(medmnist, info["python_class"])
    return cls(split=split, download=True, size=size)


def _stats_path(name, size):
    return Path(__file__).resolve().parents[1] / "data" / "stats" / f"{name}_{size}.json"



def compute_train_stats(name, size=28):
    """Compute channel mean/std from ONLY the official training images."""
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset: {name}")

    path = _stats_path(name, size)

    if path.exists():
        saved = json.loads(path.read_text())
        mean, std = saved["mean"], saved["std"]
    else:
        ds = _raw_dataset(name, "train", size)
        arr = np.asarray(ds.imgs)

        if arr.ndim == 3:
            arr = arr[..., None]

        total_sum = None
        total_sq_sum = None
        total_pixels = 0

        for i in range(0, len(arr), 1000):
            batch = arr[i:i + 1000].astype(np.float64) / 255.0

            batch_sum = batch.sum(axis=(0, 1, 2))
            batch_sq_sum = (batch ** 2).sum(axis=(0, 1, 2))

            if total_sum is None:
                total_sum = np.zeros_like(batch_sum)
                total_sq_sum = np.zeros_like(batch_sq_sum)

            total_sum += batch_sum
            total_sq_sum += batch_sq_sum
            total_pixels += batch.shape[0] * batch.shape[1] * batch.shape[2]

        mean_arr = total_sum / total_pixels
        std_arr = np.sqrt(
            np.maximum(total_sq_sum / total_pixels - mean_arr ** 2, 1e-12)
        )

        mean = mean_arr.tolist()
        std = std_arr.tolist()

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"mean": mean, "std": std}, indent=2))

    DATASETS[name]["mean"] = mean
    DATASETS[name]["std"] = std

    return mean, std



def _stratified_indices(labels, fraction, seed):
    """Pick a seeded, approximately proportional subset from training labels."""
    y = np.asarray(labels).reshape(-1)
    rng = np.random.default_rng(seed)
    counts = np.bincount(y)
    desired = max(len(counts[counts > 0]), round(len(y) * fraction))
    allocation = counts * fraction
    take = np.floor(allocation).astype(int)
    take[(counts > 0) & (take == 0)] = 1
    while take.sum() < desired:
        candidates = np.flatnonzero(take < counts)
        if not len(candidates):
            break
        j = candidates[np.argmax(allocation[candidates] - take[candidates])]
        take[j] += 1
    while take.sum() > desired:
        candidates = np.flatnonzero(take > 1)
        if not len(candidates):
            break
        j = candidates[np.argmax(take[candidates] - allocation[candidates])]
        take[j] -= 1
    result = np.concatenate([rng.choice(np.flatnonzero(y == cls), n, replace=False)
                             for cls, n in enumerate(take) if n > 0])
    rng.shuffle(result)
    return result.tolist()


def get_loaders(dataset_name, fraction=1.0, seed=0, augment=True, size=28, batch_size=128):
    """Return train, validation, test loaders using unchanged official splits."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if size not in (28, 64, 128, 224):
        raise ValueError("Use an official MedMNIST resolution")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    mean, std = compute_train_stats(dataset_name, size)
    normal = [transforms.ToTensor(), transforms.Normalize(mean, std)]
    train_transform = transforms.Compose((globals()["augment"](dataset_name) if augment else []) + normal)
    eval_transform = transforms.Compose(normal)
    train_ds = _raw_dataset(dataset_name, "train", size)
    val_ds = _raw_dataset(dataset_name, "val", size)
    test_ds = _raw_dataset(dataset_name, "test", size)
    train_ds.transform = train_transform
    val_ds.transform = eval_transform
    test_ds.transform = eval_transform
    if fraction < 1:
        train_ds = Subset(train_ds, _stratified_indices(train_ds.labels, fraction, seed))
    generator = torch.Generator().manual_seed(seed)
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0),
        DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0),
    )
