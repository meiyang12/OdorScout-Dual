# Reproducibility

## What is frozen

The public package preserves three 12-epoch checkpoints (seeds 57, 107 and 157), the feature normalization arrays, the network definition, the ordered training-pair index and the candidate feature matrix. The matching reference wheel has SHA-256 `1fcfa03e3609be5ac2b2b512f4b3075e77fef9e619f56eeb0b8a0e5debcb0339`. The public build updates the packaging, removes the internal web server and records release status in the manifest. Its wheel has a different checksum.

The historical model manifest records a comparison on 1,580 pairs. This is a record of the earlier evaluation. The public smoke test uses a single registered example to check installation, library size and rank order.

## What can be reproduced

- Check all public training pair keys and source links offline with `python tools/verify_data.py`.
- Run `python -m unittest discover -s tests -v` after installing the package.
- Set `ODORSCOUT_ESM_DIR` to the verified encoder directory before running the tests to include the full-library smoke test.
- Compare library rankings only on the same candidate set. The application contains 5,193 compounds. The paper used 4,999 candidates for the library benchmark. The 194 additional entries carry a separate category.

The historical training table and the query registry serve different purposes. The bundled registry matches 155 of the 273 training sequences exactly, leaving 118 without an offline exact match. These records remain in the data export. The query checks apply to all commands that score sequences. The public release does not claim an end-to-end re-fit of the full historical dataset through this interface.

## Building from source

Use a clean environment with Python 3.12 and the build frontend.

```sh
python -m pip install build
python -m build
```

The source archive includes the labeled tables. The wheel includes the compact pair index used to check overlap. ESM-2 is an independent download and never included in the wheel.
