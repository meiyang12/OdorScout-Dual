import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from importlib.metadata import version

from tools.verify_data import verify, check, ROOT
import odorscout_dual

PACKAGE = Path(odorscout_dual.__file__).parent


class DistributionTests(unittest.TestCase):
    def test_version(self):
        self.assertEqual(version("odorscout-dual"), "1.0.1")
        self.assertEqual(odorscout_dual.__version__, "1.0.1")

    def test_index(self):
        result = verify(package=PACKAGE)
        self.assertEqual(
            (result["pairs"], result["positive"], result["negative"]),
            (14317, 1382, 12935),
        )
        self.assertEqual(
            (result["receptors"], result["compounds"], result["evidence"]),
            (273, 564, 15508),
        )

    def test_frozen_files(self):
        model = json.loads((PACKAGE / "dual/model_manifest.json").read_bytes())
        self.assertEqual(model["input_dimensions"], [2560, 177])
        self.assertEqual(model["seeds"], [57, 107, 157])
        for name, expected in model["files"].items():
            check(PACKAGE / "dual" / name, expected)
        for name, expected in json.loads(
            (PACKAGE / "input_checksums.json").read_bytes()
        ).items():
            check(PACKAGE / name, expected)

    def test_candidates(self):
        c = json.loads((PACKAGE / "candidate_library.json").read_bytes())
        self.assertEqual(len(c), 5193)
        self.assertEqual(len({r["inchikey"] for r in c}), 5193)
        self.assertEqual(sum(r["category"] == "Standard library" for r in c), 4999)

    def test_bad_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "sample"
            file.write_bytes(b"altered")
            with self.assertRaises(ValueError):
                check(file, hashlib.sha256(b"reference").hexdigest())

    def test_provenance(self):
        from odorscout_dual.service import Dual
        from odorscout_dual.compat.qc.provenance import verified_external

        self.assertTrue(verified_external())
        # The offline entry check must reject an unregistered query.
        obj = Dual.__new__(Dual)
        obj.registry = {}
        obj.training_sources = {}
        self.assertTrue(obj.provenance("A" * 300, "")[1])

    @unittest.skipUnless(
        os.environ.get("ODORSCOUT_ESM_DIR"),
        "Set ODORSCOUT_ESM_DIR to test local inference",
    )
    def test_library_ranking(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.tsv"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "odorscout_dual.service",
                    "rank",
                    "--fasta",
                    str(ROOT / "examples/receptor.fasta"),
                    "--out",
                    str(out),
                ],
                cwd=tmp,
                check=True,
            )
            with out.open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f, delimiter="\t"))
            self.assertEqual([int(row["rank"]) for row in rows], list(range(1, 5194)))
            values = [float(row["dual_logit"]) for row in rows]
            self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))


if __name__ == "__main__":
    unittest.main()
