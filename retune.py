"""Independent forward validation for each architecture and loss combination."""

import csv
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from controls import learn
from data import DEV, month_sample
from train import features, split, save

METHODS = ("linear_L2", "mlp_L2", "linear_L1", "mlp_L1")
GRID = list(itertools.product((0.0003, 0.001, 0.003), (0.0, 0.0001)))
SEEDS = (6140, 6141, 6142)


def tensors(parts, b):
    a, _ = split(parts, b)
    x, z = features(a, b)
    return torch.from_numpy(x.toarray()), a["y"], torch.from_numpy(z.toarray()), b["y"]


def select(folds):
    # One common epoch across folds, never the best epoch in each separately.
    mean = np.mean(folds, axis=0)
    k, e = np.unravel_index(mean.argmin(), mean.shape)
    return dict(
        rate=GRID[k][0],
        decay=GRID[k][1],
        epochs=int(e + 1),
        validation=float(mean[k, e]),
    )


def search(name):
    torch.set_num_threads(2)
    deep, absolute = name.startswith("mlp"), name.endswith("L1")
    parts = [dict(np.load(Path("results") / ("train_" + m + ".npz"))) for m in DEV]
    folds = []
    for i in (1, 2):
        x, y, z, t = tensors(parts[:i], parts[i])
        runs = []
        for rate, decay in GRID:
            curve = []
            learn(x, y, z, deep, absolute, 6140, rate, decay, 30, t, curve)
            runs.append(curve)
        folds.append(runs)
    best = select(folds)
    print(name, best, flush=True)
    return dict(folds=folds, best=best)


def run(out, cache):
    parts = [month_sample(cache, m)[0] for m in DEV]
    files = [out / ("train_" + m + ".npz") for m in DEV]
    for path, part in zip(files, parts):
        np.savez(path, **{k: v for k, v in part.items() if k != "train_id"})
    with ProcessPoolExecutor(
        max_workers=min(4, int(os.getenv("ML_JOBS", "2")))
    ) as pool:
        result = dict(zip(METHODS, pool.map(search, METHODS)))
    save(out / "search.json", result)
    for file in files:
        file.unlink()
    b, counts = month_sample(cache, "202505")
    x, y, z, t = tensors(parts, b)
    assert len(y) == 90000
    pred = {}
    scores = {}
    for name, entry in result.items():
        cfg = entry["best"]
        mae = []
        for seed in SEEDS:
            p = learn(
                x,
                y,
                z,
                name.startswith("mlp"),
                name.endswith("L1"),
                seed,
                cfg["rate"],
                cfg["decay"],
                cfg["epochs"],
            )
            pred[f"{name}_{seed}"] = p
            mae.append(float(abs(p - t).mean()))
        scores[name] = dict(mae=mae, mean=float(np.mean(mae)))
        print(name, scores[name], flush=True)
    save(out / "refits.json", dict(scores=scores, counts=counts))
    with (out / "refits.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow([*b, *pred])
        w.writerows(zip(*b.values(), *pred.values()))


if __name__ == "__main__":
    run(Path("results"), Path("data"))
