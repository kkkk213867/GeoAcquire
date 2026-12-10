# Validation Scope

- Six deterministic chemistry, bounded-loss, betting-direction, and fixed-sequence
  stopping tests pass.
- Reference table reconstruction checks 880 development evaluations and 80
  independent-confirmation evaluations, including full-precision means, seed SD,
  regrets, violation counts, and the five-repeat runtime decomposition.
- Actual CPU policy refitting was checked on AMES and AqSolDB with all five seeds,
  both tolerances, and all four main methods: 80 evaluations. Independent BACE
  and Tox21 NR-AhR refitting adds another 80 evaluations. Acquisition saving,
  test excess loss, metric regret, selected target fraction, and calibration excess
  match the frozen reference records exactly in these checks.
- Geometry-expert training, OOF fitting, prediction export, and serving-benchmark
  entry points pass import and argument-parser checks with the pinned upstream source.
- The upstream source fetcher has been exercised. The optional checkpoint is not
  bundled; its expected checksum is fixed in the fetching script.
- Full GPU expert retraining and a new hardware timing workload were not repeated
  as part of these packaging checks. The provided training settings and frozen
  numerical inputs distinguish these paths from table reconstruction.
