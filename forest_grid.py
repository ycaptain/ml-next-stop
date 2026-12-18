"""Post hoc forest sensitivity. Original selections and test files stay fixed."""

from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from threadpoolctl import threadpool_limits

from data import DEV, month_sample
from train import features, save, split

GRID = [(depth, frac) for depth in (16, 32, None) for frac in (0.15, 0.50)]


def predict(cfg, x, y, z):
    depth, frac = cfg
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=depth,
        min_samples_leaf=5,
        max_features=frac,
        random_state=6140,
        n_jobs=5,
    )
    return model.fit(x, y).predict(z)


def run(out, cache):
    parts = [month_sample(cache, m)[0] for m in DEV]
    scores = np.zeros((2, len(GRID)))
    for i in (1, 2):
        b = parts[i]
        a, _ = split(parts[:i], b)
        x, z = features(a, b)
        for j, cfg in enumerate(GRID):
            p = predict(cfg, x, a["y"], z)
            scores[i - 1, j] = abs(p - b["y"]).mean()
            print(DEV[i], cfg, scores[i - 1, j], flush=True)
    mean = scores.mean(axis=0)
    best = int(mean.argmin())
    save(
        out / "forest_grid.json",
        dict(grid=GRID, folds=scores.tolist(), mean=mean.tolist(), selected=best),
    )
    # February has already been examined. This is a sensitivity check.
    b, _ = month_sample(cache, "202502")
    a, n = split(parts, b)
    assert n == 0
    x, z = features(a, b)
    p = predict(GRID[best], x, a["y"], z)
    np.save(out / "forest_feb.npy", p)
    print("Expanded forest", GRID[best], mean, "Feb MAE", abs(p - b["y"]).mean())


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        run(Path("results"), Path("data"))
