# Changelog

## 1.0.1

- Added an exact source index covering the 273 published training sequences. Kept accession, family and sequence checks for query scoring.
- Released original training features, offline refitting and per-seed verification. Reproduced all three checkpoints byte for byte on the reference Linux runtime.
- Kept the 1.0.0 network, trained weights, normalization, training labels and evidence unchanged.

## 1.0.0

- Published the command-line implementation of OdorScout Dual with three frozen checkpoints and a library of 5,193 candidates.
- Included the training pairs and their supporting evidence as separate, linked tables.
- Preserved the source checks, numerical model and preprocessing of the verified distribution. Excluded web routes, deployment settings and private project files.
- Added checks for the packaged assets, data provenance and external encoder files.

See [Reproducibility](docs/reproducibility.md) for coverage and limitations.
