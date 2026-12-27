# Training data

The model 1.0.0 dataset contains all 14,317 training observations after deduplication. One row corresponds to one complete protein sequence and one complete InChIKey. The order matches the training index in the installed model.

| Evidence grade | Positive | Negative | Total |
| --- | ---: | ---: | ---: |
| Gold | 1,023 | 10,159 | 11,182 |
| Silver | 359 | 2,776 | 3,135 |
| Total | 1,382 | 12,935 | 14,317 |

The set covers 60 species, 273 receptors and 564 chemical structures. Of the receptors, 151 have both response classes, 41 have only negatives and 81 have only positives.

## Refit the published model

Use `python tools/reproduce_paper.py --data data --out paper_refit` with NumPy and PyTorch installed. See the [full procedure and verification reports](../docs/reproducibility.md).

## Files

[paper_inputs.npz](paper_inputs.npz) stores four arrays. The 273 rows of `protein` contain the global ESM-2 mean followed by the mean over mapped pocket positions (1,280 columns each). Rows are keyed by `protein_ids`, the sorted sequence hashes. The 564 rows of `ligand` store 217 raw RDKit descriptors in model-manifest order, keyed by `ligand_smiles`. Only training entities are included. These matrices are the unscaled inputs to the trainable model. The [source index](../src/odorscout_dual/qc/training_sources.json) connects each sequence hash to the training name, species and DOI list.

[training.tsv](training.tsv) uses UTF-8 and tab separators. The original structure field was renamed from `isomeric_smiles` to `smiles` for the CLI. The sequences, isomeric structures, ordered pair identities and binary labels are unchanged. Internal review notes and development subset flags are omitted.

| Column | Meaning |
| --- | --- |
| pair_id | SHA-256 of the uppercase amino acid sequence, an underscore and the complete InChIKey |
| sequence | Amino acid sequence used for modeling |
| smiles | Isomeric SMILES supplied to the descriptor calculation |
| label | 1 for a reported active pair, 0 for a negative under the recorded assay conditions |
| inchikey | Full structure identifier |
| species, receptor | Source annotations for the receptor |
| grade | Evidence grade of the curated pair |

[evidence.tsv](evidence.tsv) provides the many-to-one link from observations to training pairs. Join on `pair_id`. The `evidence_id` identifies a source observation. The fields `source`, `doi` and `evidence_grade` identify its origin and evidence tier. The field `pair_label` repeats the adjudicated training label. There are 14,934 M2iOR observations and 574 observations from additional literature curation. Multiple observations can support the same training pair. Joining this file before fitting would give extra weight to repeated records.

Gold denotes directly traceable evidence. Silver denotes observations accepted with qualifications. The label describes the experimental context and should not be extrapolated to every dose or assay. Untested pairs are not encoded as negatives.

[manifest.json](manifest.json) records file hashes for these tables and the fingerprint of the original research file. Its digest differs from that of the compact export because the export contains a different column set. Run `python tools/verify_data.py` from the repository root to verify both tables against the model's training index without invoking the model.

These files contain the training set only. They exclude the external benchmark and soybean pod borer validation results. See the [source and rights notice](../NOTICE.md).
