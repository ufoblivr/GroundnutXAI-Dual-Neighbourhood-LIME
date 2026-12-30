"""Replay the original 12 probability fits using only the archived records and NumPy."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CODES = "ELS ER HL LLS ND R".split()
FIT = 256


def records(name):
    with (ROOT / "tables" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y, tolerance):
    np.testing.assert_allclose(x, y, rtol=0, atol=tolerance)


def verify_trees(code):
    trees = np.loadtxt(ROOT / "tables" / "tree_traces" / (code + ".txt"), skiprows=1, max_rows=400)
    np.testing.assert_array_equal(trees[:, 0], np.arange(1, 401))
    paths = np.loadtxt(ROOT / "tables" / "tree_traces" / (code + ".txt"), skiprows=403)
    inputs = np.array([float(r[code]) for r in records("catboost_inputs")])
    close(inputs[paths[:, 2].astype(int)], paths[:, 3], 6e-8)
    for i, leaf in enumerate(trees[:, 1], start=1):
        steps = paths[paths[:, 0] == i]
        np.testing.assert_array_equal(steps[:, 1], np.arange(len(steps)))
        partial = np.cumsum(steps[:, 5] * (2 ** steps[:, 1]))
        np.testing.assert_array_equal(partial, steps[:, 6])
        check(leaf == (partial[-1] if len(partial) else 0), (code, i, leaf))
    classes = [r for r in records("catboost_softmax") if r["photo"] == code]
    raw = np.array([float(r["Raw score"]) for r in classes])
    # The saved text displays each tree increment with six decimal places.
    close(trees[:, 2:].sum(axis=0), raw, 0.00021)
    exp = np.exp(raw - raw.max())
    close(exp / exp.sum(), [float(r["Probability"]) for r in classes], 1e-7)


def replay(rows, effects, report, saved, code, scale):
    k = int(report["K"])
    check(len(rows) == 320 and len(effects) == k, (code, scale))
    for i, row in enumerate(rows):
        check(int(row["mask"]) == i and row["subset"] == ("fit" if i < FIT else "test"), row)
    z = np.asarray([list(r["bits"]) for r in rows], dtype=float)
    np.testing.assert_array_equal(z, saved[f"masks_{scale}_42"])
    areas = np.bincount(saved[f"labels_{scale}"].ravel(), minlength=k)
    np.testing.assert_array_equal(areas, [int(r["pixels"]) for r in effects])
    close(100 * (z @ areas) / areas.sum(), [float(r["visible_pct"]) for r in rows], .0051)
    p = np.array([[float(r[c]) for c in CODES] for r in rows])
    close(p.sum(axis=1), 1.0, 4e-7)
    same = np.max(abs(p - saved[f"scores_{scale}_42"]), axis=1) <= 1e-6
    y = p[:, CODES.index(code)]
    d = 1 - np.sqrt(z.mean(axis=1))
    w = np.exp(-0.5 * (d / 0.25) ** 2)
    close(w, [float(r["weight"]) for r in rows], 5.1e-7)
    x = np.column_stack([np.ones(len(z)), z])
    train = x[:FIT]
    penalty = np.eye(k + 1)
    penalty[0, 0] = 0
    gram = train.T @ (w[:FIT, None] * train) + penalty
    beta = np.linalg.solve(gram, train.T @ (w[:FIT] * y[:FIT]))
    estimate = x @ beta
    close(beta[1:], [float(r["coefficient"]) for r in effects], 5e-7)
    close(estimate, [float(r["estimate"]) for r in rows], 6e-7)
    # Scores in masks.csv were printed to seven decimal places.
    for split, label in [(slice(0, FIT), "Fit"), (slice(FIT, None), "Test")]:
        obs, wt, pred = y[split], w[split], estimate[split]
        error = obs - pred
        mean = np.average(obs, weights=wt)
        r2 = 1 - (wt @ error**2) / (wt @ (obs - mean)**2)
        close(r2, float(report[label + " R²"]), 2e-5)
    mae = 100 * np.average(abs(error), weights=wt)
    close([beta[0], y[0], estimate[0], mae],
          [float(report[c]) for c in ["β₀", "Intact P", "LIME", "Test MAE (pp)"]], 2e-5)
    print(f"{code:>3} {scale}   K={k:2d}   test R2={r2:8.5f}   MAE={mae:8.5f} pp")
    return [(code, scale, int(i)) for i in np.flatnonzero(~same)]


def main():
    fits, masks, coefficients = map(records, ["lime_fits", "masks", "coefficients"])
    check((len(fits), len(masks), len(coefficients)) == (12, 3840, 578), "Incomplete tables")
    exceptions = []
    for code in CODES:
        verify_trees(code)
        with np.load(ROOT / "reference" / (code + ".npz"), allow_pickle=False) as saved:
            for scale in ("40", "80"):
                def select(data):
                    return [r for r in data if r["photo"] == code and r["request"] == scale]
                report, = [r for r in fits if r["Photo"] == code and r["Request"] == scale]
                exceptions.extend(replay(select(masks), select(coefficients), report, saved, code, scale))
    check(exceptions == [("ND", "80", 156)], f"Unexpected archive comparison: {exceptions}")
    print("Verified 2,400 tree rows, 12 fits, 3,840 masks and 578 region coefficients.")
    print("Known difference from the earlier archive reproduced: ND, request 80, mask 156.")


if __name__ == "__main__":
    main()
