"""Fit an RMS-only HGB reference and compare it with saved MOMENT scores."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from evaluate import Cohort, DRAWS, LABELS, PARTS, ROOT, SEED, digest, require
from replay_primary import BUDGETS, axis_weights

ROLES = {"moment": "i5_rms0", "moment_rms": "i5_rms1"}
METRICS = ("rbF1_05", "AUROC", "AP")
RANK_DRAWS = 1000
BASE = 20261123


def cells():
    return [(budget, repeat) for budget in BUDGETS for repeat in (range(5) if budget != 100 else (0,))]


def verified(path, sha):
    require(digest(path) == sha, f"Digest mismatch: {path.name}")


def fit(cache, budgets):
    with np.load(cache, allow_pickle=False) as archive:
        keep = archive["partition"] == "dev"
        keep &= archive["core5_complete"] & (archive["dev_fold"] > 0)
        rid, events, y, x = (archive[k][keep] for k in ("record_id", "event_group", "y_end", "X_secondary"))
    rms = np.sqrt(np.mean(x[:, :5] ** 2, axis=2))
    subsets = pd.read_csv(budgets).groupby(["budget_pct", "repeat"]).event_group.agg(set)
    models = {}
    details = []
    for budget, repeat in cells():
        assigned = subsets.at[budget, repeat]
        used = np.isin(events, list(assigned))
        ids, idx, counts = np.unique(rid[used], return_inverse=True, return_counts=True)
        weights = 1 / counts[idx]
        weights /= weights.mean()
        fitted = []
        for label in y[used].T:
            if label.min() == label.max():
                fitted.append(int(label[0]))
                continue
            model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, l2_regularization=1,
                                                    class_weight="balanced", early_stopping=False,
                                                    random_state=BASE + repeat)
            model.fit(rms[used], label, sample_weight=weights)
            fitted.append(model)
        models[budget, repeat] = fitted
        details.append(dict(budget=budget, repeat=repeat, assigned_event_groups=len(assigned),
                            eligible_training_events=int(np.unique(events[used]).size),
                            records=len(ids), windows=int(used.sum())))
    return models, details


def rank(cohort, prediction, weights):
    # Process one label at a time and integrate over exact score ties.
    results = {metric: np.full((len(weights), 3), np.nan) for metric in ("AUROC", "AP")}
    record_to_window = weights[:, cohort.ri] / cohort.sizes[cohort.ri]
    for k in range(3):
        p = prediction[:, k]
        order = np.argsort(-p, kind="stable")
        sorted_p = p[order]
        last = np.flatnonzero(np.r_[sorted_p[1:] != sorted_p[:-1], True])
        w = record_to_window[:, order]
        y = cohort.y[order, k]
        tp = np.cumsum(w * y, axis=1)[:, last]
        fp = np.cumsum(w * ~y, axis=1)[:, last]
        earlier_tp = np.pad(tp[:, :-1], ((0, 0), (1, 0)))
        earlier_fp = np.pad(fp[:, :-1], ((0, 0), (1, 0)))
        npos, nneg = tp[:, -1], fp[:, -1]
        valid = (npos > 0) & (nneg > 0)
        ap_precision = np.divide(tp, tp + fp, where=tp + fp > 0, out=np.zeros_like(tp))
        results["AUROC"][valid, k] = (((fp[valid]-earlier_fp[valid]) * (tp[valid]+earlier_tp[valid]))
                                       .sum(1) * .5 / (npos[valid]*nneg[valid]))
        results["AP"][valid, k] = (((tp[valid]-earlier_tp[valid]) * ap_precision[valid]).sum(1)
                                   / npos[valid])
    return results


def evaluation(part, cache, cohort_path, archive, models, output):
    with np.load(cohort_path, allow_pickle=False) as src:
        ix, rid, calib, y = (src[f"{part}_{k}"] for k in ("window_idx", "record_id", "calib", "y"))
    with np.load(cache, allow_pickle=False) as src:
        np.testing.assert_array_equal(np.flatnonzero(src["core5_complete"] & (src["partition"] == part)), ix)
        for k, observed in (("record_id", rid), ("calib", calib), ("y_end", y)):
            np.testing.assert_array_equal(src[k][ix], observed)
        rms = np.sqrt(np.mean(src["X_secondary"][ix, :5] ** 2, axis=2))
    cohort = Cohort(rid, calib, y)
    weights = cohort.draws("calib", np.random.default_rng(np.random.SeedSequence([SEED, PARTS.index(part), 0])), DRAWS)
    per_cell = {}
    rms_prob = {}
    for (budget, repeat), fitted in models.items():
        rms_prob[f"b{budget}_r{repeat}"] = np.column_stack([
            np.full(len(rid), m, float) if isinstance(m, int) else m.predict_proba(rms)[:, 1] for m in fitted
        ])
        probabilities = {"rms": rms_prob[f"b{budget}_r{repeat}"]}
        for role, prefix in ROLES.items():
            path = archive / "predictions" / f"{prefix}_channel0_exclude0_hgb_b{budget}_r{repeat}.npz"
            with np.load(path, allow_pickle=False) as source:
                probabilities[role] = source[part]
        for role, p in probabilities.items():
            metrics = {"rbF1_05": cohort.f1(p, weights)} | rank(cohort, p, weights[:RANK_DRAWS + 1])
            per_cell[role, budget, repeat] = metrics
    np.savez_compressed(output / f"{part}_rms_predictions.npz", **rms_prob)
    return per_cell


def aggregate(part, per_cell):
    absolute, contrasts = [], []
    for metric in METRICS:
        count = DRAWS if metric == "rbF1_05" else RANK_DRAWS
        pool = {}
        for role, budget in product(("rms", *ROLES), BUDGETS):
            repeats = range(1) if budget == 100 else range(5)
            combined = np.stack([per_cell[role, budget, r][metric] for r in repeats], axis=1)
            pooled = np.einsum("br,brl->bl", axis_weights(len(repeats), 21)[:count + 1], combined)
            pool[role, budget] = pooled.mean(axis=1)
            for label, values in zip(("macro", *LABELS), (pool[role, budget], *pooled.T)):
                lo, hi = np.nanpercentile(values[1:], [2.5, 97.5])
                absolute.append(dict(part=part, metric=metric, budget=budget, role=role, label=label,
                                     estimate=values[0], lo=lo, hi=hi, valid=int(np.isfinite(values[1:]).sum())))
        keys = list(product(ROLES, BUDGETS))
        delta = np.column_stack([pool[role, budget] - pool["rms", budget] for role, budget in keys])
        draws = delta[1:][np.isfinite(delta[1:]).all(axis=1)]
        scale = draws.std(axis=0, ddof=1)
        standardized = np.divide(np.abs(draws - delta[0]), scale, out=np.zeros_like(draws), where=scale > 0)
        critical = np.quantile(standardized.max(axis=1), .95)
        lo, hi = np.quantile(draws, [.025, .975], axis=0)
        for i, (role, budget) in enumerate(keys):
            point = delta[0, i]
            contrasts.append(dict(part=part, metric=metric, budget=budget, role=role, estimate=point,
                                  lo=lo[i], hi=hi[i], simultaneous_lo=point-critical*scale[i],
                                  simultaneous_hi=point+critical*scale[i], valid=len(draws), draws=count))
    return absolute, contrasts


def check_points(path, result):
    key = ["part", "metric", "budget", "role", "label"]
    original = pd.read_csv(path).query("unit == 'calib' and metric in @METRICS")
    original = original.assign(role=original.role.map({"candidate": "moment_rms", "control": "moment"}))
    actual = result.query("role != 'rms'").set_index(key).sort_index()
    expected = original.set_index(key).sort_index()
    pd.testing.assert_index_equal(actual.index, expected.index)
    np.testing.assert_allclose(actual.estimate, expected.estimate, atol=2e-7, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "Use a new output directory")
    pin = json.loads((ROOT / "reference/rms_inputs.json").read_text(encoding="utf-8"))
    budget_path = ROOT / "splits/label_budgets_v2.csv"
    cohort_path = args.archive / "cohort_i5.npz"
    original = args.archive / "test_cell_metrics.csv"
    for source, key in ((args.cache, "labeled_cache"), (budget_path, "budgets"),
                        (cohort_path, "cohort"), (original, "original_results")):
        verified(source, pin[key])
    for name, sha in pin["predictions"].items():
        verified(args.archive / "predictions" / name, sha)
    args.out.mkdir(parents=True)
    with threadpool_limits(limits=2):
        models, fitted = fit(args.cache, budget_path)
        print("Fitted 16 RMS-only heads from training folds 1–4.", flush=True)
        absolute, contrasts = [], []
        for part in PARTS:
            a, c = aggregate(part, evaluation(part, args.cache, cohort_path, args.archive, models, args.out))
            absolute.extend(a)
            contrasts.extend(c)
            print(f"Scored {part} against the two saved MOMENT panels.", flush=True)
    frame = pd.DataFrame(absolute)
    check_points(original, frame)
    frame.to_csv(args.out / "rms_cells.csv", index=False)
    pd.DataFrame(contrasts).to_csv(args.out / "rms_contrasts.csv", index=False)
    pd.DataFrame(fitted).to_csv(args.out / "rms_training_scope.csv", index=False)
    receipt = {"scope": "post hoc reuse of test-D and test-R", "new_inference": True,
               "fitted_rms_ensembles": len(models), "training_folds": [1, 2, 3, 4], "threshold": .5,
               "protocol_sha256": digest(ROOT / "V08_ANALYSIS_PROTOCOL.md"),
               "runner_sha256": digest(Path(__file__)),
               "outputs": {p.name: digest(p) for p in sorted(args.out.iterdir()) if p.is_file()}}
    (args.out / "rms_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("Archived MOMENT point estimates verified against the original tables.")


if __name__ == "__main__":
    main()
