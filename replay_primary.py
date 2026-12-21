"""Replay the v2.4 primary analysis from the original saved predictions on CPU."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate import Cohort, DRAWS, LABELS, PARTS, ROOT, SEED, digest, require, summarize

BASE = 20261123
SEEDS = tuple(range(BASE, BASE + 5))
PRE_SEEDS = (20261201, 20261202, 20261203)
BUDGETS = (10, 25, 50, 100)
METHODS = ("random", "ae", "mpr")
UNITS = ("calib", "record")
KEYS = ["inputs", "part", "unit", "budget", "metric", "method", "label"]


def axis_weights(n, axis):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, axis]))
    return np.vstack((np.full(n, 1/n), rng.multinomial(n, np.full(n, 1/n), size=DRAWS)/n))


def pool(panel, method, inputs, budget):
    repeats = (0,) if budget == 100 else range(5)
    wr, ws = axis_weights(len(repeats), 11), axis_weights(len(SEEDS), 12)
    if method == "random":
        x = np.stack([np.stack([panel[method, budget, r, s, 0] for s in SEEDS], axis=1)
                      for r in repeats], axis=1)
        return np.einsum("br,bs,brsl->bl", wr, ws, x, optimize=True)
    pres = (BASE, *PRE_SEEDS) if (method, inputs) in (("mpr", 5), ("ae", 8)) else (BASE,)
    wp = axis_weights(len(pres), 10)
    x = np.stack([np.stack([np.stack([panel[method, budget, r, s, p]
                                    for s in SEEDS], axis=1) for r in repeats], axis=1)
                  for p in pres], axis=1)
    return np.einsum("bp,br,bs,bprsl->bl", wp, wr, ws, x, optimize=True)


def rows(values, **cell):
    for name, column in zip(("macro", *LABELS), (values.mean(axis=1), *values.T)):
        yield cell | {"metric": "rbF1_05", "label": name} | summarize(column)


def holm(frame):
    adjusted = pd.Series(index=frame.index, dtype=float)
    for _, group in frame.groupby(["method", "inputs", "part", "unit", "metric", "label"]):
        p = group.p.sort_values(kind="stable")
        adjusted.loc[p.index] = np.minimum(1, np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)))
    return adjusted


def replay(archive):
    ledger = json.loads((ROOT / "reference/archive_files.json").read_text(encoding="utf-8"))
    for name, sha in ledger.items():
        require(digest(archive / name) == sha, f"Archive digest mismatch for {name}")
    paths = sorted(name for name in ledger if name.startswith("predictions/"))
    require(len(paths) == 960, "Expected the 960 archived Phase 1 checkpoints")
    absolute, paired = [], []
    for inputs, (j, part) in product((5, 8), enumerate(PARTS)):
        with np.load(archive / f"cohort_i{inputs}.npz", allow_pickle=False) as source:
            cohort = Cohort(*(source[f"{part}_{key}"] for key in ("record_id", "calib", "y")))
        probabilities = {}
        for name in paths:
            _, method, n, b, r, s, p = Path(name).stem.split("_")
            if int(n[1:]) == inputs:
                key = method, int(b[1:]), int(r[1:]), int(s[1:]), int(p[1:])
                with np.load(archive / name, allow_pickle=False) as source:
                    probabilities[key] = source[part]
        for k, unit in enumerate(UNITS):
            rng = np.random.default_rng(np.random.SeedSequence([SEED, j, k]))
            weights = cohort.draws(unit, rng, DRAWS)
            panel = {key: cohort.f1(prob, weights) for key, prob in probabilities.items()}
            for budget in BUDGETS:
                pools = {method: pool(panel, method, inputs, budget) for method in METHODS}
                for method, values in pools.items():
                    cell = dict(inputs=inputs, part=part, unit=unit, budget=budget, method=method)
                    absolute.extend(rows(values, **cell))
                    if method != "random":
                        paired.extend(rows(values - pools["random"], **cell))
            del panel
            print(f"Scored {len(probabilities)} archived panels for i{inputs}, {part}, {unit}", flush=True)
    contrasts = pd.DataFrame(paired)
    contrasts["p_holm_4"] = holm(contrasts)
    return pd.DataFrame(absolute).drop(columns="p"), contrasts


def check_reference(actual, reference):
    expected = pd.read_csv(ROOT / "reference" / reference).set_index(KEYS).sort_index()
    actual = actual.set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(expected.index, actual.index)
    for name in actual.columns:
        np.testing.assert_allclose(actual[name], expected[name], rtol=0, atol=1e-12, err_msg=name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Original phase1_locked directory")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    require(not args.out.exists(), "Use a new output directory")
    with threadpool_limits(limits=2):
        absolute, paired = replay(args.archive)
    check_reference(absolute, "primary_cells.csv")
    check_reference(paired, "primary_paired.csv")
    args.out.mkdir(parents=True)
    absolute.to_csv(args.out / "primary_cells.csv", index=False)
    paired.to_csv(args.out / "primary_paired.csv", index=False)
    print(f"Matched {len(absolute)} absolute and {len(paired)} paired primary rows to archived reference.")


if __name__ == "__main__":
    main()
