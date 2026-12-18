"""Exploratory development-only comparisons, not a fresh test or a model selection rerun."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from data import month_sample
from followup import keys, lookup
from threadpoolctl import threadpool_limits
from torch import nn
from train import baselines, features, split

torch.set_num_threads(2)


def metrics(y, p):
    e = np.abs(y - p)
    return [
        round(float(e.mean()), 4),
        round(float(np.sqrt(np.mean(e**2))), 4),
        int((e > 300).sum()),
    ]


def learn(
    x,
    y,
    z,
    deep,
    absolute,
    seed,
    rate=0.001,
    decay=0.0001,
    epochs=29,
    valid=None,
    curve=None,
):
    torch.manual_seed(seed)
    d = x.shape[1]
    model = (
        nn.Sequential(
            nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
        if deep
        else nn.Linear(d, 1)
    )
    opt = torch.optim.Adam(model.parameters(), lr=rate, weight_decay=decay)
    loss = nn.L1Loss() if absolute else nn.MSELoss()
    # One permutation stream shared across architectures and losses in each seed.
    shuffle = torch.Generator().manual_seed(seed)
    target = torch.tensor(y / 60, dtype=torch.float32)
    for epoch in range(epochs):
        for ix in torch.randperm(len(y), generator=shuffle).split(512):
            opt.zero_grad()
            loss(model(x[ix]).flatten(), target[ix]).backward()
            opt.step()
        if valid is not None:
            with torch.no_grad():
                val_pred = model(z).flatten().numpy().astype(float) * 60
                curve.append(float(np.mean(abs(valid - val_pred))))
    with torch.no_grad():
        return model(z).flatten().numpy().astype(float) * 60


def fold(parts, b):
    a, n = split(parts, b)
    assert a["oa"].max() < b["od"].min()
    x, z = features(a, b)
    x, z = [torch.from_numpy(m.toarray()) for m in (x, z)]
    y = b["y"]
    p = baselines(a, b)
    p["lookup"], count = lookup(a, b, p["pair_median"])
    pairs = defaultdict(list)
    for key, t in zip(keys(a), a["y"]):
        pairs[key[:2]].append(t + key[2])
    runtime = {k: np.median(v) for k, v in pairs.items()}
    p["runtime_only"] = np.array(
        [
            runtime[k[:2]] - k[2] if k[:2] in runtime else v
            for k, v in zip(keys(b), p["pair_median"])
        ]
    )
    summary = {k: metrics(y, v) for k, v in p.items()}
    print("baselines", summary, flush=True)
    for seed in [6140, 6141, 6142]:
        for deep in (False, True):
            for absolute in (False, True):
                v = learn(x, a["y"], z, deep, absolute, seed)
                name = ("mlp" if deep else "linear") + ("_L1" if absolute else "_L2")
                summary.setdefault(name, []).append(metrics(y, v))
                if deep and absolute:
                    for threshold in [1, 2, 5, 10, 20]:
                        blend = np.where(count >= threshold, p["lookup"], v)
                        summary.setdefault("gate" + str(threshold), []).append(
                            metrics(y, blend)
                        )
                print(seed, name, summary[name][-1], flush=True)
    return dict(
        training=len(a["y"]), purged=n, valid=len(y), columns=x.shape[1], scores=summary
    )


def run():
    months = [month_sample(Path("data"), m)[0] for m in ["202411", "202412", "202501"]]
    results = {}
    for i, k in [(1, "Dec"), (2, "Jan")]:
        results[k] = fold(months[:i], months[i])
        (Path("results/controls.json")).write_text(json.dumps(results, indent=2))
    with open(Path("results/controls.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "method",
                "Dec_MAE",
                "Jan_MAE",
                "average_MAE",
                "average_monthly_RMSE",
                "average_monthly_count_over_300s",
            ]
        )
        for k in results["Dec"]["scores"]:
            stats = np.array(
                [np.atleast_2d(v["scores"][k]).mean(axis=0) for v in results.values()]
            )
            w.writerow([k, *stats[:, 0].round(3), *stats.mean(axis=0).round(3)])


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
