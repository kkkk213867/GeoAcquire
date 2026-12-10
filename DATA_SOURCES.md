# Data and Third-Party Software

The MIT license covers the GeoAcquire implementation. It does not replace the
licenses or attribution requirements of upstream datasets, SCAGE, RDKit, or other
dependencies. No third-party model source or weight file is vendored here.

- **Therapeutics Data Commons** supplies the 22 development tasks through its
  public API. The aliases in `configs/tdc22.yaml` map directly to benchmark names.
  See [the benchmark documentation](https://tdcommons.ai/benchmark/admet_group/)
  and [the original dataset/benchmark paper](https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/hash/4c56ff4ce4aaf9573aa5dff913df997a-Abstract-round1.html).
- **AqSolDB** is the underlying aqueous-solubility dataset used in the serving
  workload: [Scientific Data, DOI 10.1038/s41597-019-0151-1](https://doi.org/10.1038/s41597-019-0151-1).
- **MoleculeNet BACE and Tox21 NR-AhR** supply independent confirmation tasks:
  [Chemical Science, DOI 10.1039/C7SC02664A](https://doi.org/10.1039/C7SC02664A).
  Download locations and source column mappings are explicit in `configs/confirmation.yaml`.
- **SCAGE** is fetched from its [official repository](https://github.com/KazeDog/scage)
  at commit `578236f0995190095a681aba19498b392c42f8cf`.
  Its [method paper](https://doi.org/10.1038/s41467-025-59634-0) describes the
  pretrained expert. Upstream notices and license remain in that separate checkout.
- **RDKit** provides molecular canonicalization, fingerprints, descriptors, and
  conformer preparation. [Extended-connectivity fingerprints](https://doi.org/10.1021/ci100050t),
  [distance geometry](https://doi.org/10.1021/acs.jcim.5b00654), and the
  [Merck molecular force field](https://onlinelibrary.wiley.com/doi/10.1002/%28SICI%291096-987X%28199604%2917%3A5/6%3C490%3A%3AAID-JCC1%3E3.0.CO%3B2-P)
  are existing tools used by the implementation.
- **Betting and learn-then-test** provide the risk-test foundations:
  [bounded-mean betting](https://doi.org/10.1093/jrsssb/qkad009) and
  [LTT](https://doi.org/10.1214/24-AOAS1998).

The compact input archives contain public molecular representations, reference
targets, numerical OOF quantities, and expert predictions needed to reconstruct
the decisions. They contain no private molecule-owner or patient identifiers.
The original data terms continue to apply to molecular observations. Predictions,
losses, and reference summaries are research outputs, not biological validation.

The frozen archives use normalized tar metadata and omit runtime device fields,
machine paths, and historical source-directory labels. Retained numerical CSV
fields are preserved at their recorded precision. `index.json` files describe
archive membership and checksums. Raw operational logs and training checkpoints
are intentionally excluded.
