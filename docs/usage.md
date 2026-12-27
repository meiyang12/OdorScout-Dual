# Inputs and outputs

Use a new path for each output. Set `ODORSCOUT_ESM_DIR` to the local encoder directory or supply `--esm-dir` for each command.

### Single receptor

Supply one FASTA entry. The verified release accepts 200 to 1,022 standard amino acids and checks both receptor quality and sequence origin. The optional `--accession` argument accepts a versioned public accession for verification. The example in [examples](../examples) comes from a published fruit fly panel. Its two labeled rows are already in the training set.

- `rank` returns compound name, full InChIKey, library category, rank and the ensemble logit.
- `pair` accepts either `--inchikey` for a library member or `--smiles` for a single molecule. A compound outside the library receives its insertion position relative to the library.
- Optional `--shap` values describe feature contributions against a reference set. The optional sensitivity outputs describe model perturbations, with atom effects available only for SMILES input.

### Tables

`batch` requires `sequence` and `smiles`. Optional fields are `query_id` and `accession`. Output contains the row number, submitted identifier, status and, for accepted inputs, the structure identifier, score and rank. An unscored row is not a negative observation.

`prepare`, `train` and `validate` require those two inputs and a binary `label` column. Only supply experimentally supported labels. Each table needs both classes and distinct sequence–structure pairs. Other columns in the public training file are provenance metadata.

### Model evaluation

`train` creates an independent model directory. Select it using `--model-dir` when evaluating it. `validate` rejects exact overlap with training pairs and supports exact receptor, ligand and double holdouts. Exact sequence disjointness does not imply homology separation. External performance assessment requires independently assembled data. The bundled examples do not qualify as a test set.

For the original training dataset, use `odorscout-dual reproduce --data data --out paper_refit`. Both `prepare` and `train` recognize the published `training.tsv` by name and digest and require its companion files. See [reproducibility](reproducibility.md).
