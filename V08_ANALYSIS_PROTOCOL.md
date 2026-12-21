# v0.8 exploratory analysis specification

The v0.8 revision extends the paper after the earlier OscGrid test results were available. The prior results and test-access receipts remain the reference. The additional analyses address four fixed label budgets and the original two holdouts.

## RMS-only comparator

Fit three binary histogram gradient boosting heads on the five whole-window channel RMS values in secondary physical units. Use the core-five eligible windows, development folds 1–4, the exact archived budget subsets, inverse record-size weights normalised to mean one, and the settings of the original MOMENT HGB comparison. Use 120 iterations, 15 maximum leaves, L2 regularisation one, balanced class weights and seed 20261123 plus the subset repetition. Use the available constant classifier for a single-class training cell. These settings are fixed across all tests. Use the original 0.5 decision threshold. The unused development-fold labels provide no fitting, hyperparameter or threshold decisions for this comparator.

Compute 16 RMS-only fits and make one test prediction pass per fit. Compare the saved outputs of both original MOMENT variants on the same test windows and subsets. Report record-balanced macro-F1, AUROC, AP and class-level scores. Use paired calibration-cluster draws and paired label-subset draws. Use 10,000 primary and 1,000 ranking draws. Require the three ranking labels to be defined in each paired draw. Use pointwise percentile intervals and approximate bootstrap simultaneous intervals for the eight contrasts per partition and metric, comprising four budgets and two embedding variants minus RMS-only. Treat the intervals as exploratory uncertainty.

## Equal calibration-group weighting

Reuse the archived 960 CNN prediction files. Compare the original equal-record estimand with an equal-calibration-group estimand. Under the latter, each record contributes the reciprocal of the number of records in its calibration group, and that record's weight is shared equally among its windows. Preserve matched label subsets and fine-tuning and pretraining axes. Report point estimates and percentile intervals for all 32 primary contrasts. Remove each group in turn and report the range of the resulting contrasts for both weighting schemes. The deletions are sensitivity diagnostics. They do not define new significance tests.
