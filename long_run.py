"""Check both L1 training schedules through 100 epochs, without early stopping."""

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from controls import learn
from retune import SEEDS, tensors
from data import DEV, month_sample
from train import save

EPOCHS = 100


def replay_curve(x, y, z, t, seed):
    # Recreate train.fit's shared initialization and shuffling RNG, with no patience cutoff.
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.001, weight_decay=0.0001)
    target = torch.tensor(y / 60, dtype=torch.float32)
    scores = []
    for _ in range(EPOCHS):
        for rows in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            loss = nn.functional.l1_loss(net(x[rows]).flatten(), target[rows])
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = net(z).flatten().numpy().astype(float) * 60
            scores.append(float(abs(p - t).mean()))
    return scores


def curves(seed):
    torch.set_num_threads(2)
    with threadpool_limits(limits=1, user_api="blas"):
        parts = [month_sample(Path("data"), m)[0] for m in DEV]
        results = {"replay": [], "matched": []}
        for i in (1, 2):
            x, y, z, t = tensors(parts[:i], parts[i])
            results["replay"].append(replay_curve(x, y, z, t, seed))
            scores = []
            learn(x, y, z, True, True, seed, epochs=EPOCHS, valid=t, curve=scores)
            results["matched"].append(scores)
            print("100 epochs", seed, DEV[i], flush=True)
        return results


def summarize(curves):
    a = np.array(curves)
    mean = a.mean(axis=(0, 1))
    best = int(mean.argmin())
    return dict(
        curves=curves,
        mean=mean.tolist(),
        epoch=best + 1,
        minimum=mean[best],
        seed_epochs=(a.mean(axis=1).argmin(axis=1) + 1).tolist(),
        gain=float(min(mean[:30]) - mean[best]),
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(
        max_workers=max(1, min(3, int(os.getenv("ML_JOBS", "2"))))
    ) as pool:
        trials = list(pool.map(curves, SEEDS))
    report = {key: summarize([trial[key] for trial in trials]) for key in trials[0]}
    save(Path("results/long_run.json"), dict(seeds=SEEDS, **report))
    for name, r in report.items():
        print(
            name,
            r["seed_epochs"],
            r["epoch"],
            r["minimum"],
            r["gain"],
            r["mean"][29],
            r["mean"][-1],
        )
