# OdorScout Dual v1.0.1

**Rank candidate odorants for an insect odorant receptor.** OdorScout Dual combines full-length and pocket-level protein representations with molecular descriptors. It ranks compounds within each eligible receptor and reports how individual inputs affect its score.

## Downloads

| File | Contents |
| --- | --- |
| **[Software package · ZIP](https://github.com/meiyang12/OdorScout-Dual/raw/refs/heads/main/downloads/OdorScout-Dual-1.0.1-software.zip)** | Start here. Includes the [Python wheel](https://github.com/meiyang12/OdorScout-Dual/raw/refs/heads/main/downloads/odorscout_dual-1.0.1-py3-none-any.whl), trained model, examples and encoder setup helper. |
| **[Training data · ZIP](https://github.com/meiyang12/OdorScout-Dual/raw/refs/heads/main/downloads/OdorScout-Dual-1.0.1-training-data.zip)** | Labeled pairs, evidence links, input features, standalone refit script and reference checksums. |

[Installation](#installation) · [Reproduce the paper model](#reproduce-the-paper-model) · [First run](#first-run) · [Commands](#commands) · [Training data](#training-data) · [Reproducibility](docs/reproducibility.md) · [File checksums](downloads/SHA256SUMS) · [Citation](CITATION.cff)

## What is included

| Resource | Included in this repository |
| --- | --- |
| Inference | Three trained checkpoints, feature normalization and a 5,193-compound library |
| Training set | [14,317 labeled pairs](data/training.tsv) from 273 receptors and 564 odorants |
| Evidence | [15,508 supporting observations](data/evidence.tsv) linked to 94 publication DOIs |
| External dependency | [File list and checksums](resources/download_manifest.json) for ESM-2 650M, downloaded separately |

## Installation

Use **Python 3.11 or 3.12**. Extract the [software ZIP](https://github.com/meiyang12/OdorScout-Dual/raw/refs/heads/main/downloads/OdorScout-Dual-1.0.1-software.zip) and open a terminal in the folder containing `downloads/`, `examples/` and `tools/`. You do not need a GitHub account or the training dataset to run the model.

<details>
<summary>Alternatively, clone the repository</summary>

```sh
git clone https://github.com/meiyang12/OdorScout-Dual.git
cd OdorScout-Dual
```

</details>

Create a clean environment.

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run

```sh
python -m pip install downloads/odorscout_dual-1.0.1-py3-none-any.whl
python -m pip check
odorscout-dual --version
```

To audit the training data, extract the training ZIP and run `python tools/verify_data.py` from its top-level folder. The same command works in a clone of the full repository.

For an offline installation, obtain the dependencies and the separate encoder files on a connected machine first. The installed wheel contains the trained Dual model and a training-pair index. The complete labeled tables live in the repository under `data/`.

## Reproduce the paper model

The published model remains **OdorScout Dual 1.0.0**. Package 1.0.1 adds a verified training workflow and complete offline source coverage for **273 of 273 receptors**. The original labels and weights are unchanged.

After installing the wheel, open the extracted **training data ZIP** at the level containing `data/` and `tools/`. A repository clone works too.

```sh
python tools/verify_data.py
odorscout-dual reproduce --data data --out paper_refit
```

This CPU command trains all three networks from random initialization on **14,317 pairs** using the archived features. No encoder download is needed for this step. It checks every parameter and training score against the paper model after fitting. Read `paper_refit/verification.json` and use a fresh output directory for each run.

In the original Linux environment all three checkpoint files matched **byte for byte**. Our Windows run gave slightly different scores but identical orderings on all 273 training panels. For strict verification, add `--require-exact`. See [tested environments and verification reports](docs/reproducibility.md) for the standalone training command and the scope of these checks.

## First run

Fetch and verify the pinned ESM-2 files once (about 2.6 GB). Use a new directory or one containing exactly matching files. The helper does not overwrite mismatched weights.

```sh
python tools/encoder_files.py --directory ../odorscout-esm2 --download
python tools/encoder_files.py --directory ../odorscout-esm2
odorscout-dual rank --fasta examples/receptor.fasta --esm-dir ../odorscout-esm2 --out ranking.tsv
```

The example uses *Drosophila melanogaster* from the training data. It checks installation and is not an independent evaluation. Choose a new output filename each time. Open `ranking.tsv` as a tab-separated file. Expect 5,193 rows, with the highest-scoring compound first. The table contains `compound`, `inchikey`, `category`, `rank` and `dual_logit`. The score (`dual_logit`) is relative to other candidates for this receptor. The application does not assign binary activity labels or report binding probabilities.

The encoder runs locally. Queries must pass receptor quality and provenance checks for the supported non-vector research scope. Outside the offline registry, supplying a versioned public accession can trigger a sequence lookup at NCBI. An unresolved source does not produce ranks.

## Commands

| Command | Purpose |
| --- | --- |
| `rank` | Rank the complete library for one FASTA record. |
| `pair` | Score one compound specified by a library InChIKey or single-compound SMILES. |
| `batch` | Read a tab-separated query table and return each row's status. |
| `prepare` | Check a labeled table and report its composition. |
| `reproduce` | Refit the three paper networks on all 273 receptors and verify each checkpoint. |
| `train` | Fit a separate model on eligible user data. |
| `validate` | Check overlap with training data and evaluate ranking performance. |

### Score a compound or a table

Use a single FASTA entry containing 200 to 1,022 standard amino acids. For a single compound, supply either `--smiles` or `--inchikey`. The example uses ethanol to illustrate the file format. A custom molecule outside the library receives an insertion rank.

```sh
odorscout-dual pair --fasta examples/receptor.fasta --smiles CCO --esm-dir ../odorscout-esm2 --out pair.json
```

For a tab-separated batch, include `sequence` and `smiles`. Optional columns are `query_id` and `accession`. Read the returned `status` before using scores. A rejected input has no activity assignment.

```sh
odorscout-dual batch --pairs examples/pairs.tsv --esm-dir ../odorscout-esm2 --out batch.tsv
odorscout-dual pair --help
```

Add `--shap` to a pair query for molecular descriptor contributions. The optional `--receptor-effects` and `--atom-effects` flags report sensitivity to perturbations. Atom effects require SMILES input. Explanations describe changes in model scores. They do not establish a binding mechanism.

## Training data

Each row in `data/training.tsv` represents one sequence and one structure. The export contains **1,382 positive and 12,935 negative pairs** from 60 species. Gold and Silver describe source evidence. Use `pair_id` to find the corresponding study DOIs in `data/evidence.tsv`. Repeated observations support a single label and should not be counted as additional training pairs. See the [data dictionary](data/README.md).

### Check your own data

Supply `sequence`, `smiles` and a binary experimental `label` (0 or 1). The example checks the file format with two labeled rows.

```sh
odorscout-dual prepare --pairs examples/labelled.tsv --esm-dir ../odorscout-esm2 --out audit.json
```

### Fit and evaluate a separate model

Use your own eligible training and independent evaluation tables in place of the two filenames below. Both need records from both response classes. Choose an output directory that does not already exist.

```sh
odorscout-dual train --pairs my_train.tsv --esm-dir ../odorscout-esm2 --out fitted_model
odorscout-dual validate --pairs my_test.tsv --model-dir fitted_model --holdout receptor --esm-dir ../odorscout-esm2 --out validation.json
```

The default holdout excludes identical training pairs. Use `receptor`, `ligand` or `double` to enforce additional exclusions by exact identifier. These checks do not separate close homologues. For ranking with your own model, add `--model-dir fitted_model` to the rank command.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing encoder manifest | Run the download helper once and point `--esm-dir` at the directory containing `download_manifest.json`. |
| Output already exists | Choose a new filename or output folder. |
| Source verification fails | Check the accession and sequence against the deposited record. A valid sequence can still fall outside the supported scope. |
| Overlap detected | Use an independent test set. The examples are part of the training data. |

## Reuse and citation

The application library has 194 more candidates than the 4,999-compound research benchmark. The [reproducibility notes](docs/reproducibility.md) distinguish exact source coverage from the separate quality checks for new sequences.

See [CITATION.cff](CITATION.cff) to cite this version. For data reuse, cite the relevant primary publications listed in the evidence table. The original code is available under the [MIT license](LICENSE). [Attribution and terms](NOTICE.md) describe the data, pretrained models and external sources separately.
