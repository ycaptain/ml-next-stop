"""Forward validation, then a fixed February comparison."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from data import DEV, month_sample
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

torch.set_num_threads(2)
seed = 6140
grid = {
    "ridge": [[a] for a in (0.1, 1, 10, 100)],
    "forest": [[depth, leaf] for depth in (8, 16) for leaf in (5, 20)],
    "mlp": [[rate, decay] for rate in (0.001, 0.0003) for decay in (0.0, 0.0001)],
}


def split(parts, b):
    a = {k: np.concatenate([m[k] for m in parts]) for k in b}
    keep = a["oa"] < b["od"].min()
    assert a["day"].max() < b["day"].min()
    assert a["oa"][keep].max() < b["od"].min()
    return {k: v[keep] for k, v in a.items()}, int(sum(~keep))


def features(a, b, drop=""):
    def raw(z):
        clock = z["pd"].astype("datetime64[s]").astype(int)
        hour = 2 * np.pi * (clock % 86400) / 86400
        weekday = 2 * np.pi * ((clock // 86400 + 3) % 7) / 7
        x = [z["delay"]]
        if drop != "duration":
            x.append(z["duration"])
        if drop != "time":
            x.extend((np.sin(hour), np.cos(hour), np.sin(weekday), np.cos(weekday)))
        return np.column_stack(x), np.column_stack((z["orig"], z["dest"]))

    u, s = raw(a)
    v, t = raw(b)
    normal = StandardScaler().fit(u)
    enc = OneHotEncoder(handle_unknown="ignore").fit(s)

    def design(x, c):
        blocks = [csr_matrix(normal.transform(x))]
        if drop != "stations":
            blocks.append(enc.transform(c))
        return hstack(blocks, format="csr", dtype=np.float32)

    return design(u, s), design(v, t)


def baselines(a, b):
    groups = defaultdict(list)
    for i, j, y in zip(a["orig"], a["dest"], a["y"]):
        groups[i, j].append(y)
    mean = {k: np.mean(v) for k, v in groups.items()}
    med = {k: np.median(v) for k, v in groups.items()}
    pairs = list(zip(b["orig"], b["dest"]))

    def predict(table, fallback):
        return np.array([table.get(k, fallback) for k in pairs])

    return {
        "schedule": -b["delay"],
        "carry": np.zeros(len(pairs)),
        "pair_mean": predict(mean, a["y"].mean()),
        "pair_median": predict(med, np.median(a["y"])),
    }


def fit_network(cfg, X, y, epochs, rng, squared=False, query=None, valid=None):
    """Return the fitted predictor so large test sets can be evaluated in batches."""
    history = []
    torch.manual_seed(rng)
    model = nn.Sequential(
        nn.Linear(X.shape[1], 64),
        nn.ReLU(),
        nn.Linear(64, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.Adam(model.parameters(), lr=cfg[0], weight_decay=cfg[1])
    rows = torch.from_numpy(X.toarray())
    target = torch.tensor(y / 60, dtype=torch.float32)

    def predict(query):
        with torch.no_grad():
            return model(query).flatten().numpy().astype(float) * 60

    for epoch in range(1, epochs + 1):
        for ix in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            criterion = nn.functional.mse_loss if squared else nn.functional.l1_loss
            loss = criterion(model(rows[ix]).flatten(), target[ix])
            loss.backward()
            opt.step()
        if valid is not None:
            history.append(float(np.mean(abs(valid - predict(query)))))
            if epoch - np.argmin(history) - 1 >= 4:
                break
    return predict, history


def fit(name, cfg, X, y, Z, valid=None, epochs=30, rng=seed, squared=False):
    start = perf_counter()
    history = []
    if name == "mlp":
        query = torch.from_numpy(Z.toarray())
        network, history = fit_network(cfg, X, y, epochs, rng, squared, query, valid)

        def predict():
            return network(query)
    else:
        if name == "ridge":
            model = Ridge(alpha=cfg[0], solver="lsqr", tol=1e-6)
        else:
            model = RandomForestRegressor(
                n_estimators=200,
                max_depth=cfg[0],
                min_samples_leaf=cfg[1],
                max_features=0.15,
                random_state=rng,
                n_jobs=5,
            )
        model.fit(X, y)

        def predict():
            return model.predict(Z)

    elapsed = perf_counter() - start
    start = perf_counter()
    pred = predict()
    return pred, elapsed, perf_counter() - start, history


def save(path, d):
    path.write_text(json.dumps(d, indent=2) + "\n")


def tune(months, out):
    folds = []
    for i in (1, 2):
        b = months[i]
        a, purge = split(months[:i], b)
        X, Z = features(a, b)
        fold = dict(
            n=len(a["y"]),
            purged=purge,
            p=X.shape[1],
            valid=len(b["y"]),
            baseline={
                k: float(np.mean(abs(b["y"] - v))) for k, v in baselines(a, b).items()
            },
        )
        for name, options in grid.items():
            fold[name] = []
            for cfg in options:
                pred, _, _, curve = fit(name, cfg, X, a["y"], Z, b["y"])
                mae = min(curve) if curve else np.mean(abs(b["y"] - pred))
                fold[name].append(dict(cfg=cfg, mae=float(mae), curve=curve))
                print(i, name, cfg, mae, flush=True)
        folds.append(fold)
        save(out / "folds.json", folds)
    config = {}
    scores = {}
    for name in grid:
        means = np.mean([[r["mae"] for r in f[name]] for f in folds], axis=0)
        idx = int(means.argmin())
        config[name] = grid[name][idx]
        scores[name] = float(means[idx])
        if name == "mlp":
            epochs = [int(np.argmin(f[name][idx]["curve"])) + 1 for f in folds]
    choice = dict(
        config=config,
        scores=scores,
        model=min(scores, key=scores.get),
        epochs=int(np.ceil(np.mean(epochs))),
        best_epochs=epochs,
    )
    save(out / "selection.json", choice)
    print(choice, flush=True)
    return choice


def test(parts, b, choice, out):
    a, n = split(parts, b)
    meta = dict(purged=n, n=len(a["y"]), seconds={})
    preds = baselines(a, b)
    X, Z = features(a, b)
    meta["p"] = X.shape[1]
    for name, cfg in choice["config"].items():
        pred, train, infer, _ = fit(name, cfg, X, a["y"], Z, epochs=choice["epochs"])
        meta["seconds"][name] = [train, infer]
        preds[name] = pred
    for rng in (6141, 6142):
        preds["mlp" + str(rng)] = fit(
            "mlp",
            choice["config"]["mlp"],
            X,
            a["y"],
            Z,
            epochs=choice["epochs"],
            rng=rng,
        )[0]
    name = choice["model"]
    for drop in ("stations", "time", "duration"):
        X, Z = features(a, b, drop)
        preds["no_" + drop] = fit(
            name, choice["config"][name], X, a["y"], Z, epochs=choice["epochs"]
        )[0]
    save(out / "fit.json", meta)
    with (out / "predictions.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow([*b, *preds])
        w.writerows(zip(*b.values(), *preds.values()))
    for k, v in preds.items():
        print(
            k, np.mean(abs(v - b["y"])), np.mean((v - b["y"]) ** 2) ** 0.5, flush=True
        )


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    months = []
    counts = {}
    for m in DEV:
        d, counts[m] = month_sample(args.cache, m)
        months.append(d)
    choice = tune(months, out)
    b, counts["202502"] = month_sample(args.cache, "202502")
    save(out / "counts.json", counts)
    test(months, b, choice, out)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run()
