"""Build an OscGrid evaluation index, audit splits, or score a prediction pair."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
PARTS = ("test_D", "test_R")
LABELS = ("ML1", "ML2", "ML3")
PROBS = tuple(f"p_{label}" for label in LABELS)
BUDGET_SIZES = {10: 27, 25: 68, 50: 136, 100: 273}
DRAWS = 10_000
SEED = 20261224


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_splits():
    return pd.read_csv(ROOT / "splits/splits_v2.csv", dtype={
        "record_id": str, "event_group": str, "calib": str,
        "partition": str, "dev_fold": "Int64",
    })


def audit(pretraining):
    split = read_splits()
    require(not split[["record_id", "event_group", "calib", "partition"]].isna().any().any(),
            "Missing split identifiers")
    require(split.record_id.is_unique, "A source record is assigned more than once")
    require(split.partition.value_counts().to_dict() == {"dev": 342, "test_D": 80, "test_R": 58},
            "Unexpected frozen partition sizes")
    require(split.event_group.nunique() == 478, "Unexpected event group count")
    require(split.groupby("event_group").partition.nunique().max() == 1,
            "An event group crosses partitions")
    require(split.groupby("event_group").dev_fold.nunique().max() == 1,
            "An event group crosses development folds")
    dev = split.partition.eq("dev")
    require(split.loc[dev, "dev_fold"].between(0, 4).fillna(False).all()
            and split.loc[~dev, "dev_fold"].eq(-1).fillna(False).all(), "Invalid development fold")
    held_out = set(split.loc[split.partition.eq("test_D"), "calib"])
    require(len(held_out) == 24 and held_out.isdisjoint(split.loc[~split.partition.eq("test_D"), "calib"]),
            "test_D calibration fingerprints overlap another partition")
    train = set(split.loc[dev & split.dev_fold.gt(0), "event_group"])
    budgets = pd.read_csv(ROOT / "splits/label_budgets_v2.csv", dtype={"event_group": str})
    require(not budgets.duplicated().any(), "Duplicate budget rows")
    require(set(budgets.repeat) == set(range(5)) and set(budgets.budget_pct) == BUDGET_SIZES.keys(),
            "Unexpected budget design")
    for repeat in range(5):
        previous = set()
        for budget, size in BUDGET_SIZES.items():
            subset = set(budgets.loc[budgets.repeat.eq(repeat) & budgets.budget_pct.eq(budget), "event_group"])
            require(len(subset) == size and previous < subset <= train,
                    f"Invalid nesting, size or training membership for budget {budget}, repetition {repeat}")
            previous = subset
        require(previous == train, "The 100% budget must exhaust the training pool")
    result = {"records": len(split), "partitions": split.partition.value_counts().to_dict(),
              "event_groups": 478, "test_D_calibration_groups": len(held_out),
              "test_R_shared_with_dev": len(set(split.loc[dev, "calib"])
                                           & set(split.loc[split.partition.eq("test_R"), "calib"])),
              "budget_sizes": BUDGET_SIZES}
    if pretraining:
        manifest = pd.read_csv(pretraining, dtype={"record_id": str, "calib": str})
        require(not manifest.status.isna().any(), "Missing pretraining manifest status")
        kept = manifest.loc[manifest.status.eq("kept"), ["record_id", "calib"]]
        blocked = set(split.loc[~dev | split.dev_fold.eq(0), "record_id"])
        require(not kept.empty and not kept.isna().any().any(), "Missing kept pretraining identifiers")
        require(blocked.isdisjoint(kept.record_id), "A kept pretraining entry uses a test or dev0 source")
        require(held_out.isdisjoint(kept.calib), "A kept pretraining entry uses a test_D fingerprint")
        result["kept_pretraining_manifest_rows"] = len(kept)
    return result


def index(cache, part, inputs, output):
    with np.load(cache, allow_pickle=False) as archive:
        mask = archive["partition"] == part
        if inputs == 5:
            mask &= archive["core5_complete"]
        i = np.flatnonzero(mask)
        record_id, calib, view, end = (archive[k][i] for k in
                                       ("record_id", "calib", "file_name", "end_sample"))
        frame = pd.DataFrame(archive["y_end"][i], columns=LABELS)
    frame.insert(0, "calib", calib)
    frame.insert(0, "record_id", record_id)
    frame.insert(0, "window_id", [f"{name}:{sample}" for name, sample in zip(view, end)])
    known = read_splits().set_index("record_id").loc[record_id]
    require((known.partition.to_numpy() == part).all() and np.array_equal(known.calib, calib),
            "Window cache disagrees with frozen partition or calibration assignments")
    expected = json.loads((ROOT / "reference/cohorts.json").read_text(encoding="utf-8"))[f"i{inputs}"][part]
    require(len(frame) == expected["windows"] and frame.record_id.nunique() == expected["records"]
            and frame.calib.nunique() == expected["calibration_groups"], "Unexpected window cohort size")
    require(frame.window_id.is_unique, "Duplicate window ID")
    frame.to_csv(output, index=False, mode="x")


class Cohort:
    def __init__(self, records, calib, y):
        require(y.shape == (len(records), 3) and len(records) > 0 and np.isin(y, (0, 1)).all(),
                "Expected a nonempty binary array of three targets")
        ids, first, self.ri, self.sizes = np.unique(
            records, return_index=True, return_inverse=True, return_counts=True)
        require(np.array_equal(calib[first][self.ri], calib), "One source record has multiple calibrations")
        self.n = len(ids)
        self.groups, self.gi = np.unique(calib[first], return_inverse=True)
        self.y = y.astype(bool)

    def draws(self, unit, rng, n_draws):
        member = self.gi if unit == "calib" else np.arange(self.n)
        n = len(self.groups) if unit == "calib" else self.n
        weights = np.ones((n_draws + 1, self.n))
        weights[1:] = rng.multinomial(n, np.full(n, 1/n), size=n_draws)[:, member]
        return weights

    def f1(self, prob, weights):
        require(prob.shape == self.y.shape and np.isfinite(prob).all()
                and (prob >= 0).all() and (prob <= 1).all(), "Invalid prediction probabilities")
        pred = prob >= .5
        confusion = np.stack((self.y & pred, ~self.y & pred, self.y & ~pred), axis=-1)
        counts = np.zeros((self.n, 3, 3), dtype=float)
        np.add.at(counts, self.ri, confusion)
        counts /= self.sizes[:, None, None]
        values = (weights @ counts.reshape(self.n, -1)).reshape(len(weights), 3, 3)
        tp, fp, fn = np.moveaxis(values, -1, 0)
        den = 2*tp + fp + fn
        return np.divide(2*tp, den, out=np.zeros_like(tp), where=den != 0)

    def ranking(self, prob):
        weights = 1/self.sizes[self.ri]
        auc, ap = [], []
        for y, p in zip(self.y.T, prob.T):
            auc.append(float(roc_auc_score(y, p, sample_weight=weights)) if np.any(y) and not np.all(y)
                       else None)
            ap.append(float(average_precision_score(y, p, sample_weight=weights)) if np.any(y) else None)
        return {"AUROC": labelled_dict(auc), "AP": labelled_dict(ap)}


def labelled_dict(values):
    return {"macro": float(np.mean(values)) if None not in values else None, **dict(zip(LABELS, values))}


def summarize(values):
    valid = values[1:]
    n = len(valid)
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {"estimate": float(values[0]), "lo": float(lo), "hi": float(hi),
            "se": float(valid.std(ddof=1)), "valid": n, "draws": n,
            "p": min(1., 2*(min((valid <= 0).sum(), (valid >= 0).sum())+1)/(n+1))}


def read_probabilities(path, ids):
    pred = pd.read_csv(path, dtype={"window_id": str})
    supplied = pred.window_id
    require(supplied.is_unique and not supplied.isna().any()
            and len(ids) == len(supplied) and set(ids) == set(supplied),
            f"Missing, unexpected or duplicate window IDs in {path.name}")
    return pred.set_index("window_id").loc[ids, list(PROBS)].to_numpy(dtype=float)


def score(truth, predictions, reference, unit, draws, seed):
    frame = pd.read_csv(truth, dtype={"window_id": str, "record_id": str, "calib": str})
    ids = frame.window_id
    require(ids.is_unique and not frame[["window_id", "record_id", "calib"]].isna().any().any(),
            "Missing or duplicate evaluation identifiers")
    cohort = Cohort(frame.record_id.to_numpy(), frame.calib.to_numpy(), frame[list(LABELS)].to_numpy())
    require(draws >= 2, "At least two bootstrap draws are required")
    unit_count = len(cohort.groups) if unit == "calib" else cohort.n
    require(unit_count >= 2, "The bootstrap requires at least two resampling units")
    weights = cohort.draws(unit, np.random.default_rng(seed), draws)
    prob = read_probabilities(predictions, ids)
    values = cohort.f1(prob, weights)
    output = {"records": cohort.n, "calibration_groups": len(cohort.groups), "windows": len(frame),
              "resampling_unit": unit, "draws": draws, "seed": seed, "threshold": .5,
              "rbF1": labelled_dict(values[0].tolist()), "ranking": cohort.ranking(prob)}
    if reference:
        ref = read_probabilities(reference, ids)
        base = cohort.f1(ref, weights)
        output["reference_rbF1"] = labelled_dict(base[0].tolist())
        output["reference_ranking"] = cohort.ranking(ref)
        delta = values - base
        output["paired_rbF1_difference"] = {
            name: summarize(column) for name, column in zip(("macro", *LABELS), (delta.mean(1), *delta.T))
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("audit")
    check.add_argument("--pretraining-manifest", type=Path)
    prepare = commands.add_parser("index")
    prepare.add_argument("--cache", required=True, type=Path)
    prepare.add_argument("--part", required=True, choices=PARTS)
    prepare.add_argument("--inputs", type=int, required=True, choices=(5, 8))
    prepare.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("--index", type=Path, required=True)
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--reference", type=Path)
    evaluate.add_argument("--unit", choices=("calib", "record"), default="calib")
    evaluate.add_argument("--draws", type=int, default=DRAWS)
    evaluate.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.command == "audit":
        output = audit(args.pretraining_manifest)
    elif args.command == "index":
        index(args.cache, args.part, args.inputs, args.out)
        return
    else:
        with threadpool_limits(limits=2):
            output = score(args.index, args.predictions, args.reference, args.unit, args.draws, args.seed)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
