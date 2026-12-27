# OdorScout Dual 1.0.0

Unzip the software archive. Start in the outer folder that contains `docs/`, `downloads/`, `examples/`, `tools/` and `resources/`. Use a new Python 3.11 or 3.12 environment. See the [project homepage](https://github.com/meiyang12/OdorScout-Dual#installation) for activation commands.

```sh
python -m pip install downloads/odorscout_dual-1.0.0-py3-none-any.whl
python -m pip check
odorscout-dual --version
python tools/encoder_files.py --directory ../odorscout-esm2 --download
odorscout-dual rank --fasta examples/receptor.fasta --esm-dir ../odorscout-esm2 --out ranking.tsv
```

The encoder is a separate 2.6 GB download. Follow [the command guide](../docs/usage.md) for other input formats. The labeled training data are a [separate download](https://github.com/meiyang12/OdorScout-Dual#downloads).
