"""Pick the demo images by fixed rules and save them as 28x28 PNGs (git-ignored).

Run from Backend/:  python -m app.demo_images [--data FOLDER]
Every rule takes the FIRST match in test-file order, so nobody picks by hand.
The test images are used only to show examples, never to choose a model, epoch
or threshold.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from app import CLASSES, STEM, core                    # importing app sets CPU only
from src.abstain import confidence_margin

OUT = core.BACKEND / "demo_images"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pick the demo images by rule (offline, CPU)")
    parser.add_argument("--data", default=str(core.BACKEND),
                        help="Backend/ folder to read models/ and results/ from")
    args = parser.parse_args(argv)
    core.DATA_DIR = Path(args.data).resolve()

    meta = core.find_model(STEM)
    names = core.class_names("octmnist")
    data = core.images("octmnist")
    test, truth = data["test_images"], data["test_labels"].reshape(-1)
    model, info = core.model_for(STEM)
    emb, probs = core.embed_and_probs(model, test, info)
    found = core.find_neighbours(core.index_for(STEM), emb, k=core.K)
    pred = probs.argmax(axis=1)
    agree = (found["labels"] == pred[:, None]).sum(axis=1)
    threshold = core.margin_threshold(STEM)
    auto = (confidence_margin(probs) >= threshold) & (agree >= core.MIN_AGREE)
    wrong = pred != truth

    rules = [
        # R1 success: for each class, the first image of it predicted correctly with AUTO-REPORT
        *((f"R1-{name}", (truth == c) & ~wrong & auto) for c, name in enumerate(CLASSES)),
        # R2 disagreement: at most 1 of the 5 neighbours agrees (the same rule as core.cases)
        ("R2-disagree", agree <= 1),
        # R3 confidently wrong: misclassified but AUTO-REPORT (abstention is not a guarantee)
        ("R3-wrong-auto", wrong & auto),
        # R4 caught: misclassified and DEFER
        ("R4-caught", wrong & ~auto),
    ]

    OUT.mkdir(exist_ok=True)
    print("| file | rule | test # | true | predicted | verdict | agree | nearest distance |")
    print("|---|---|---|---|---|---|---|---|")
    for number, (rule, mask) in enumerate(rules, 1):
        hits = np.flatnonzero(mask)
        if not len(hits):
            print(f"| none | {rule} | - | - | - | - | - | - |")
            continue
        i = int(hits[0])
        path = OUT / f"{number:02d}_{rule}_test{i}.png"
        Image.fromarray(test[i]).save(path)
        verdict = "AUTO-REPORT" if auto[i] else "DEFER TO CLINICIAN"
        # self-check: uploading this file on the page shows what the table says
        img = core.read_upload(path.read_bytes(), 1)
        assert np.array_equal(img, test[i]), f"{path.name}: the upload changes the pixels"
        assert core.picture_kind(img)["oct"], f"{path.name}: the site would refuse it as not an OCT scan"
        answer = core.predict(STEM, img)
        assert (answer["label"], answer["verdict"]) == (names[pred[i]], verdict), \
            f"{path.name}: upload gives {answer['label']}, {answer['verdict']}"
        distance = float(found["distances"][i, 0])
        copy = " (exact copy)" if distance < 1e-6 else ""
        print(f"| {path.name} | {rule} | {i} | {CLASSES[truth[i]]} | {CLASSES[pred[i]]} | {verdict} | "
              f"{agree[i]}/{core.K} | {distance:.3f}{copy} |")

    print(f"\nmargin threshold (PROVISIONAL, {core.TARGET_COVERAGE:.0%} of validation answered): "
          f"{threshold:.3f}")
    print(core.world_sentence(meta))
    # R5: the dataset where even the best model does worst. Printed only, no image.
    best = {}
    for cell in core.benchmark()["cells"]:
        if cell["mean"] > best.get(cell["dataset"], (0.0, ""))[0]:
            best[cell["dataset"]] = (cell["mean"], cell["model"])
    hardest = min(best, key=lambda d: best[d][0])
    print(f"R5 hardest dataset: {hardest} (best model {best[hardest][1]}, "
          f"mean balanced accuracy {best[hardest][0]:.4f})")
    print(f"demo images OK ({OUT})")


if __name__ == "__main__":
    main()
