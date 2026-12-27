# Reproducibility

## What is frozen

The public package preserves three 12-epoch checkpoints (seeds 57, 107 and 157), the feature normalization arrays, the network definition, the ordered training-pair index and the candidate feature matrix. The matching reference wheel has SHA-256 `1fcfa03e3609be5ac2b2b512f4b3075e77fef9e619f56eeb0b8a0e5debcb0339`. The public build updates the packaging, removes the internal web server and records release status in the manifest. Its wheel has a different checksum.

The historical model manifest records a comparison on 1,580 pairs. This is a record of the earlier evaluation. The public smoke test uses a single registered example to check installation, library size and rank order.

## What can be reproduced

- Check all public training pair keys and source links offline with `python tools/verify_data.py`.
- Run `python -m unittest discover -s tests -v` after installing the package.
- Set `ODORSCOUT_ESM_DIR` to the verified encoder directory before running the tests to include the full-library smoke test.
- Compare library rankings only on the same candidate set. The application contains 5,193 compounds. The paper used 4,999 candidates for the library benchmark. The 194 additional entries carry a separate category.

## Refit from the training archive

The training ZIP is self-contained apart from Python, NumPy and PyTorch. It includes the source of the network, its training recipe, the original input features, labels and reference checkpoints. You can reproduce the paper fit without installing the application or downloading ESM-2. From the root of the extracted training ZIP or a repository clone, run the following in a fresh Python environment.

```sh
python -m pip install numpy==2.2.6
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python tools/verify_data.py
python tools/reproduce_paper.py --data data --out paper_refit --require-exact
```

The command above targets the original Linux environment. Computation runs on the CPU even with the CUDA build of PyTorch. For a CPU-only installation use the corresponding PyTorch CPU wheel and omit `--require-exact` to inspect numerical differences. The full CLI uses Python 3.11 or 3.12 and provides the same procedure through `odorscout-dual reproduce --data data --out paper_refit`. For new sequences, select a refitted model with `--model-dir paper_refit` on the rank command and supply the separate ESM-2 files.

### What the command checks

1. Verify SHA-256 for the release tables, source index and feature archive. Reconstruct each protein key from the amino acid sequence. Match the sorted protein keys and isomeric SMILES to their feature rows. Preserve training pair order and labels.
2. Estimate each feature's mean and population standard deviation across distinct training entities. Drop columns with nonfinite or negligible standard deviation (at most 0.000001), standardize and clip to [−4, 4]. This retains 2,560 protein and 177 molecular columns.
3. Initialize each network independently with seed 57, 107 or 157. Train for 12 epochs on CPU using two PyTorch threads, AdamW (learning rate 0.001, weight decay 0.02) and a positive class weight of 12,935 / 1,382. Each epoch uses a seeded permutation split into 56 nearly equal batches.
4. After saving all three new fits, load the reference weights and compare the six normalization arrays, all 36 parameter tensors and the logits for every training pair. Compare mean logits and within-receptor orderings on the original training panels. Ties follow input order.
5. Inspect `verification.json`. The `exact` field tests numerical equality. Per-file SHA-256 equality is reported separately because serialization may vary. With `--require-exact`, numerical differences return a nonzero exit status. Without it, any differing local model is explicitly labelled in its manifest.

### Tested environments

| Runtime | Normalization arrays | Maximum absolute ensemble logit difference | Receptor lists with changed order |
| --- | --- | ---: | ---: |
| [Linux x86-64, AVX512, Python 3.10.20, torch 2.5.1+cu124](linux-refit.json) | 6/6 identical | 0 | 0/273 |
| [Windows AMD64, AVX2, Python 3.12.13, torch 2.5.1+cpu](windows-refit.json) | 6/6 identical | 0.00005150 | 0/273 |

Both tests used NumPy 2.2.6. In the Linux run we set OMP_NUM_THREADS=2, MKL_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1. All three checkpoints and the normalization archive matched the published SHA-256 values. Different hardware and library builds can change floating-point results. These checks concern the training panels only. They do not reproduce the external benchmarks, cross-validation or experimental measurements.

### Source coverage and query checks

The 1.0.0 inference registry recognized 155 training sequences. The 1.0.1 training source index links all 273 exact sequence hashes to species, receptor names and publication DOIs. The additional 118 sequences account for 1,696 already published pairs. Exact matches do not expand the scope of the online accession lookup. The index retains the training table spelling *Grapholita molesta* for one legacy *Grapholitha molesta* entry.

The archived features precede training of the Dual networks. The encoder is frozen and is not retrained. Recomputing representations with a new encoder or profile alignment can change the inputs. New queries still undergo the normal source, sequence and receptor-family checks. In a separate screen using HMMER, 272 of the 273 historical sequences passed the current query checks. *Drosophila melanogaster* Or35a (122 training pairs) had a verified source but did not meet the current family profile threshold. It remains in the fixed training set. The refit accepts only the exact training files and cannot substitute an arbitrary query.

The CLI recognizes an unchanged `training.tsv` with its companion files for `prepare` and `train`. Other datasets follow the regular query-based workflow.

## Building from source

Use a clean environment with Python 3.12 and the build frontend.

```sh
python -m pip install build
python -m build
```

The source archive includes the labeled tables. The wheel includes the compact pair index used to check overlap. ESM-2 is an independent download and never included in the wheel.
