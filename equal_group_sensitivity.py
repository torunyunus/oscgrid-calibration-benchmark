"""Compare record and calibration-group weighting of archived CNN predictions."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate import Cohort, DRAWS, PARTS, ROOT, SEED, digest, require
from replay_primary import BUDGETS, METHODS, pool


def primary_sensitivity(archive):
    ledger = json.loads((ROOT / "reference/archive_files.json").read_text(encoding="utf-8"))
    for name, sha in ledger.items():
        require(digest(archive / name) == sha, f"Archive digest mismatch: {name}")
    panel_paths = [name for name in ledger if name.startswith("predictions/")]
    output = []
    for inputs, (j, part) in product((5, 8), enumerate(PARTS)):
        with np.load(archive / f"cohort_i{inputs}.npz", allow_pickle=False) as source:
            cohort = Cohort(*(source[f"{part}_{key}"] for key in ("record_id", "calib", "y")))
        probabilities = {}
        for name in panel_paths:
            _, method, n, b, r, s, p = Path(name).stem.split("_")
            if int(n[1:]) == inputs:
                key = method, int(b[1:]), int(r[1:]), int(s[1:]), int(p[1:])
                with np.load(archive / name, allow_pickle=False) as source:
                    probabilities[key] = source[part]
        # Reuse identical group draws for both estimands.
        rng = np.random.default_rng(np.random.SeedSequence([SEED, j, 0]))
        draws = cohort.draws("calib", rng, DRAWS)
        leave_one_out = (np.arange(len(cohort.groups))[:, None] != cohort.gi).astype(float)
        per_group = 1 / np.bincount(cohort.gi)[cohort.gi]
        for name, weight in (("equal_records", np.ones(cohort.n)), ("equal_groups", per_group)):
            full = np.vstack((draws, leave_one_out)) * weight
            values = {k: cohort.f1(prob, full) for k, prob in probabilities.items()}
            # The archive's matched subset/seed bootstrap covers the first rows.
            # Each deletion is a deterministic pooled point estimate.
            boot = {k: v[:DRAWS + 1] for k, v in values.items()}
            for budget in BUDGETS:
                control = pool(boot, "random", inputs, budget).mean(1)
                for method in METHODS[1:]:
                    arm = pool(boot, method, inputs, budget).mean(1)
                    delta = arm - control
                    cuts = []
                    for arm_name in (method, "random"):
                        cell = [v[DRAWS + 1:].mean(1) for (m, b, *_), v in values.items()
                                if (m, b) == (arm_name, budget)]
                        cuts.append(np.mean(cell, axis=0))
                    changes = cuts[0] - cuts[1]
                    family_lo, lo, hi, family_hi = np.quantile(delta[1:], (.00625, .025, .975, .99375))
                    output.append(dict(inputs=inputs, part=part, budget=budget, method=method, weighting=name,
                                       groups=len(cohort.groups), pretrained=arm[0], random=control[0],
                                       estimate=delta[0], lo=lo, hi=hi, family_lo=family_lo, family_hi=family_hi,
                                       omit_min=changes.min(), omit_max=changes.max(),
                                       omit_positive=int(np.sum(changes > 0))))
    return pd.DataFrame(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a new output file")
    with threadpool_limits(limits=2):
        result = primary_sensitivity(args.archive)
    original = pd.read_csv(ROOT / "reference/primary_paired.csv")
    key = ["inputs", "part", "budget", "method"]
    expected = original.query('unit == "calib" and label == "macro"').set_index(key).sort_index()
    replication = result.query('weighting == "equal_records"').set_index(key).sort_index()
    pd.testing.assert_index_equal(replication.index, expected.index)
    np.testing.assert_allclose(replication[["estimate", "lo", "hi"]],
                               expected[["estimate", "lo", "hi"]], atol=1e-12, rtol=0)
    result.to_csv(args.out, index=False, mode="x")
    print(f"Verified the original 32 contrasts and assessed {len(result) // 2} equal-group contrasts.")


if __name__ == "__main__":
    main()
