# OscGrid calibration-group holdout benchmark

This companion implements the OscGrid evaluation protocol for three potentially overlapping event labels at the end of a causal waveform window. It provides fixed development and test assignments, matched labelled event-group budgets, a CPU evaluator, and the primary reference results from the archived multi-seed comparison.

Version 2 adds a fixed RMS-only HGB comparator, an equal-calibration-group sensitivity analysis with group deletion, and per-class reference outputs for the evaluation described in manuscript v0.8.

The original data are from Evdakov et al., “A dataset of real-world oscillograms from electrical power grids,” *Scientific Data* 13, 262 (2026). Use the version 6 release. Source assets remain under their original terms. [Dataset descriptor](https://doi.org/10.1038/s41597-026-06587-8) [OscGrid v6 data](https://doi.org/10.6084/m9.figshare.28465427.v6)

## Fixed assignments

| File | Purpose |
|---|---|
| `splits/splits_v2.csv` | One row for each of 480 raw source IDs. The ID is the prefix of the labelled export's `file_name`. `calib` is the hashed calibration fingerprint, `layout` describes channel layout, and `event_group` keeps linked duplicate records together. `class_1`–`class_3` and `complete_5` are record-level split attributes. `sig` records the three-label split stratum. |
| `splits/label_budgets_v2.csv` | Membership by budget, repetition and event group. Filter to one budget and repetition, then join to the split table on `event_group`. |
| `splits/splits_v2_summary.json` | Counts, split seed, test-D groups and checksums for the original CSVs. |
| `reference/cohorts.json` | Expected record, window and calibration-group counts by test partition and input configuration. |
| `reference/primary_*.csv` | Archived rbF1 cells and AE/MPR versus random paired contrasts, including both resampling units. |
| `reference/archive_files.json` | Relative names and hashes for the original two cohorts and 960 saved prediction arrays. |

Use development folds 1–4 for fitting and fold 0 for selection. The four training budgets contain 27, 68, 136 and 273 event groups. Within each of five repetitions, the budgets are nested. All five 100% repetitions have identical membership, so use repetition 0 for scoring the full-budget panel. Group labels are derived for split allocation and budget membership. Only use supervised labels from the selected training groups to fit a budgeted classifier.

The fitting budgets hold the labelled selection set fixed. Dev0 contributes 60 eligible event groups for core-five and 68 for eight inputs to development selection where applicable. These annotations are outside the fitting budget. The fixed RMS-only comparator makes no dev0 decisions.

`test_D` reserves calibration fingerprints disjoint from both development and `test_R`. `test_R` reserves source records and permits development fingerprint overlap. Fingerprints describe observable calibration configuration. Physical device and station identities are unavailable. For unlabelled pretraining, exclude all test source IDs, all dev0 source IDs and all `test_D` calibration fingerprints. Apply the same eligibility policy across compared arms and document duplicate screening.

To derive a fingerprint from a CFG, keep its analogue channel order. Split each analogue channel line on commas and strip whitespace from each field. For each channel, keep the name, scale, offset, primary rating, secondary rating and primary/secondary flag, which are zero-based fields 1, 5, 6, 10, 11 and 12. Keep all fields as strings and build a tuple of the channel tuples. The frozen identifier is the first ten hexadecimal characters of the SHA-1 digest of the Python UTF-8 encoded `repr` of that tuple. The layout digest uses the corresponding tuple of channel names.

## Setup and smoke test

Use Python 3.11 or newer. Run all commands in the extracted companion directory. Install requirements in an isolated Python environment.

```sh
python -m pip install -r requirements.txt
python evaluate.py audit
python evaluate.py score --index example/index.csv --predictions example/predictions.csv --reference example/reference.csv
```

The example uses invented windows, labels and predictions. The new model's record-balanced macro-F1 is about 0.876 and the reference's about 0.720. The evaluator matches by window ID, so changing prediction row order leaves the scores unchanged. Missing, duplicate or extra windows are rejected. Optionally pass `--pretraining-manifest PATH` to the audit. Its CSV needs `record_id,calib,status` columns and uses `kept` for retained entries. It checks metadata membership. Duplicate waveform screening requires the waveform inputs and is outside that command.

## Evaluate a new model

1. Obtain the version 6 labelled `labeled.csv` from the data release. Its SHA-256 is `fa3c891163c27880296c240b77c1d23d2ce41be36858ca233f774be9e86f1854`. Check the file before building the labelled cache.
2. Build the labelled cache and the evaluation index using a writable scratch directory with sufficient disk space. The window builder drops the unannotated member of a bit-identical pair, leaving 479 modelled sources. The index uses all eligible windows for the selected input configuration.

```sh
python build_labeled_v22.py --csv /path/to/labeled.csv --splits splits/splits_v2.csv --out labeled_v22.npz
python evaluate.py index --cache labeled_v22.npz --part test_D --inputs 5 --out test_D_i5.csv
```

3. Export probabilities as `window_id,p_ML1,p_ML2,p_ML3`. The ID is the source-view `file_name`, a colon and the integer endpoint sample. The index contains targets for evaluation. Use only the waveform and metadata appropriate to the prediction task when generating test scores. Select thresholds and model settings using development data. A reference file uses the same probability schema and complete window cohort.

```sh
python evaluate.py score --index test_D_i5.csv --predictions model.csv --reference control.csv
```

Use `--part test_R` for the source-record holdout and `--inputs 8` for the full input configuration. Compare models within the same input configuration and partition. The core-five cohort requires both currents and all three busbar voltages. Record-balanced macro-F1 uses a 0.5 threshold and total window weight one for each source record. AUROC and average precision are weighted point metrics. An undefined label ranking metric makes its macro value undefined. With a reference, the evaluator reports pointwise paired F1 intervals from 10,000 calibration-group draws, with `--unit record` as a sensitivity analysis. This command evaluates one matched prediction pair. It offers no correction across multiple comparisons.

## Replay the archived primary panel

Run the following command if the original `phase1_locked` directory is available. The normalized relative archive names and SHA-256 hashes identify the expected inputs. Prediction arrays and cohort targets from the original run are separate inputs. The synthetic example can run using the extracted companion alone.

```sh
python replay_primary.py --archive /path/to/phase1_locked --out replay-output
```

The replay performs no training or model inference. It reconstructs the primary 0.5-threshold outputs from all 960 archived checkpoint prediction arrays, matching label subsets and fine-tuning seeds and averaging applicable pretraining seeds. It computes 10,000 paired bootstrap draws for each resampling unit. Within-family Holm adjustment covers four budgets per method, channel condition, test partition, resampling unit and label. The script checks every reproduced point estimate, interval and included p-value against the matching saved aggregate before writing CSVs. The archived aggregate files also retain historical fields for equivalence and approximate sensitivity. The extension tables for Eng-HGB, MOMENT and DatabaseRTE are supplied for reference. The CPU replay targets the primary AE/MPR panel.

The original analysis defined the bootstrap and matching procedure in `07_revizyon_v24/analyze_locked_v24.py`. This companion ports the primary path to a standalone CPU CLI. The labelled window builder is carried forward from `04_model_v22/build_labeled_v22.py`.

## Additional v0.8 analyses

The v0.8 statistical specification is in [V08_ANALYSIS_PROTOCOL.md](V08_ANALYSIS_PROTOCOL.md). The archived references are `reference/classwise_cnn.csv`, `reference/equal_group.csv`, `reference/rms_cells.csv`, `reference/rms_contrasts.csv` and `reference/rms_training_scope.csv`. The equal-group table also contains the exploratory marginal 98.75% percentile bounds used for the four-budget family display.

```sh
python equal_group_sensitivity.py --archive /path/to/phase1_locked --out equal-group.csv
python rms_comparison.py --cache /path/to/original/labeled_v22.npz --archive /path/to/phase3_moment_locked --out rms-replay
```

The first command requires the original stored CNN probability arrays. The second uses the precise historical labelled cache and frozen MOMENT probability arrays identified in `reference/rms_inputs.json`. It performs new RMS-only fitting and scoring and verifies the previously reported MOMENT point estimates. The scripts expect the original authenticated arrays for exact replay. The public evaluator and synthetic example can run from this companion with its dependencies. The aggregate CSVs expose the manuscript's results without the internal per-window predictions.

## Attribution and distribution

Original software is available under [MIT](LICENSE). Derived manifests, aggregate results and synthetic examples are available under [CC BY 4.0](DATA_LICENSE.md). See the [attribution and release terms](RELEASE_TERMS.md) for the upstream data credits. The checksum ledger records the contents of this snapshot. [Version 2.0.0](https://github.com/torunyunus/oscgrid-calibration-benchmark/releases/tag/v2.0.0)
