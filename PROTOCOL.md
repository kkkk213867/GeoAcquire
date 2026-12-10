# Experimental Protocol

## Decision and Supervision

The cheap expert uses radius-2, 2048-bit ECFP features and LightGBM. The geometric
expert is the task-fitted SCAGE model. Five scaffold folds provide held-out expert
predictions for proper-training molecules. Their signed bounded-loss differences
supervise a 12-feature, 2D-only value regressor. Separate held-out router scores
define the quantile thresholds. A final router scores validation and test molecules.
The acquisition decision never reads a test label or a generated test conformer.

`configs/expert_settings.json` records the actual expert settings. Development
expert preparation uses one MMFF starting conformer and up to 80 optimization
iterations. Independent confirmation and the representative Dev6 timing workflow
use ten starting conformers and up to 200 iterations. Final expert fitting uses
at most 60 epochs with patience 12; OOF fitting uses at most 45 epochs with patience
8 and a validation subset inside each fold's training portion. OOF regression
checkpoints minimize internal-validation MAE; final regression checkpoints maximize
the outer validation Spearman score. These settings are distinct rather than
silently replaced with one global preprocessing or checkpoint-selection rule.

Binary tasks use Brier loss. Regression uses absolute error divided by the
proper-training target IQR and clipped at one, with the range-based fallback
implemented in the loss code. Paired excess loss is routed loss minus geometric
expert loss. It can be negative and lies in [-1, 1]. AUROC and Spearman regrets
are reported separately from this bounded-loss criterion.

## Risk Testing

The 35 interior target acquisition fractions, the always-2D/always-geometry
endpoints, ten betting fractions, and test order are fixed before calibration.
Candidates are tested from higher to lower acquisition. The first non-rejection
stops the sequence. Always using geometry is the zero-excess fallback.

A high-probability LTT guarantee requires experts and candidate policies fixed
independently of calibration, and independent calibration observations satisfying
the bounded-mean premise. The reference development and confirmation runs select
the final SCAGE checkpoint and the acquisition policy using the same validation
labels. Their recorded risk and violation values are empirical measurements,
not an independently calibrated guarantee. A new run seeking that guarantee
must select the expert checkpoint inside proper training and reserve separate
calibration observations for policy testing.

Development previously inspected the development benchmark test outcomes.
Independent confirmation therefore uses separate BACE and Tox21 NR-AhR tasks,
fixed rules, and a molecular exclusion set of 50,845 historical parent InChIKeys.
Its calibration and final test are disjoint. The fixed exclusion set is included
as an input, so reconstructing historical exploration is unnecessary.

## Aggregation

Seeds are 2027, 2039, 2053, 2063, and 2081. The main comparison uses tolerances
0.05 and 0.10 with delta 0.05, common experts, splits, candidate grid, and risk test.
Task metrics are averaged within each seed, followed by the mean and sample SD
across the five seed means. An observed violation is a task-seed mean test excess
above tolerance. This row count is not a count of independent calibration draws.

The runtime reference uses 1,997 solubility test molecules and 451 acquisitions.
Both serving arms regenerate conformers; model loading and worker warmup are
outside the measured serving stages. The selective arm additionally includes
2D prediction and routing. The ratio-of-means saving and the mean of per-repeat
savings are computed separately in the reconstruction script.
