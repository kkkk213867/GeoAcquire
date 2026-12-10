# GeoAcquire

Risk-aware selective geometry acquisition for molecular prediction. GeoAcquire
learns the signed loss difference between a cheap 2D expert and a geometric expert,
then selects a fixed acquisition threshold using betting-based learn-then-test.

## Reproduction Paths

| Path | Inputs | Computation |
| --- | --- | --- |
| Reconstruct reference tables | Included per-run records | Python standard library; no training or GPU |
| Refit acquisition policies | Included OOF labels and paired expert predictions | CPU LightGBM and RDKit; experts stay frozen |
| Retrain experts | Public molecular datasets and upstream SCAGE weights | Conformer preparation, GPU expert fitting, OOF fitting, policy evaluation |

The compressed inputs cover 22 development endpoints and two independent
confirmation tasks, each with five seeds. Large model checkpoints, environments,
raw operational logs, and dataset download caches are not part of this repository.

## Quick Start

Use Python 3.10 for the pinned reference environment. On Linux or macOS:

```bash
bash scripts/install.sh
source .venv/bin/activate
python scripts/reproduce_reference_tables.py
python -m unittest discover -s tests -v
```

The installer tries a Chinese package mirror first and falls back to PyPI if the
requested versions are unavailable. Standard installation is also supported:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

Reconstructed CSV tables appear in `results/reproduced/`. The reference main
comparison contains 880 task-seed-tolerance-method evaluations. Its acquisition
saving at tolerance 0.10 is 76.96498% for GeoAcquire. The measured serving workload
has 44.69% saving when calculated as one minus the ratio of mean pipeline times.
These are two different cost measures.

## Refit the Acquisition Policies

Restore the included compressed inputs, then run the matched comparison:

```bash
python scripts/unpack_inputs.py
python -m experiments.deferral_benchmark --config configs/tdc22.yaml \
  --policy-run-name tdc22_predictions --value-run-name tdc22_oof \
  --run-name main_comparison --max-workers 2 --lgbm-n-jobs 1
```

This refits the acquisition scores and reruns the fixed-sequence tests. It does
not train the 2D or SCAGE experts again. For a small check, append
`--tasks TDC22_AMES TDC22_AqSolDB --seeds 2027 2039 2053 2063 2081`.
The five seeds are retained because regression uncertainty uses their ensemble.

Independent confirmation uses the separate frozen inputs:

```bash
python -m experiments.deferral_benchmark --config configs/confirmation.yaml \
  --policy-run-name confirmation_predictions --value-run-name confirmation_oof \
  --run-name confirmation_comparison --max-workers 2 --lgbm-n-jobs 1
```

Other evaluation entry points are `experiments.acquisition_baselines` for
empirical/EB/Hoeffding controls, `experiments.betting_benchmark` for a common
betting test across scores, `experiments.calibration_sweep` for calibration size,
and `experiments.oracle_betting` for the label-aware oracle diagnostic. Each
entry point supports `--help`, the same relative input layout, and explicit run names.
The scripts write generated reports under `reports/`, which is ignored by Git.

## Train From Public Data

```bash
python -m pip install -r requirements-training.txt
python scripts/fetch_geometry_expert.py --weights
python scripts/retrain_experts.py --suite tdc22 --gpu 0 --workers 4
python scripts/retrain_experts.py --suite confirmation --gpu 0 --workers 4
```

The upstream expert is pinned to a public commit and its approximately 78 MB
pretrained checkpoint is checked by SHA-256. It is fetched on demand, not embedded
here. GPU training targets Linux with Python 3.10, matching the upstream compiled
graph-distance extension. To rebuild that extension for another compatible Python
or platform, run `python setup.py build_ext --inplace` inside
`external/scage/data_process` with a C compiler installed.
Training writes fresh expert checkpoints and predictions. Floating-point
libraries and accelerator kernels can affect refitted results; the bundled frozen
inputs are the exact reference for policy-level reproduction.

For the representative serving measurement, first fit the Dev6 solubility expert
and its OOF router inputs, then time fresh conformers:

```bash
python scripts/retrain_experts.py --suite dev6 --tasks TDC_AqSolDB --seeds 2027 \
  --phases train oof predict --gpu 0 --workers 4
python -m experiments.runtime_benchmark --config configs/dev6.yaml \
  --task TDC_AqSolDB --seed 2027 --budget 0.18 --repeats 5 \
  --policy-run-name dev6_predictions --value-run-name dev6_oof \
  --scage-run-name dev6_geometry --conformer-workers 64 --batch-size 64
```

Measured wall time is workload- and hardware-dependent. The reference records
retain all measured computational stages and five repetitions; timing reconstruction
does not pretend to be a new hardware measurement.

## Layout

```text
src/geoacquire/       molecular features, task loading, routing and bounded losses
experiments/         expert training, acquisition baselines and risk-test runners
configs/             relative-path task and model configurations
assets/inputs/       compressed frozen inputs with checksums
results/reference/   full-precision reference records and calibration diagnostics
scripts/             restoration, reconstruction, dependency fetching and training
tests/               chemistry and fixed-sequence regression tests
```

See [PROTOCOL.md](PROTOCOL.md) for data separation and statistical interpretation,
and [DATA_SOURCES.md](DATA_SOURCES.md) for upstream data and software attribution.
