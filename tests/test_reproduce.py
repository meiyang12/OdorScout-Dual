"""Check the full training set without fetching an encoder."""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from odorscout_dual import reproduce
from odorscout_dual.service import Dual, sequence
from tools.verify_data import DATA


class RefitTests(unittest.TestCase):
    def test_all_receptors_resolve_offline(self):
        model = Dual()
        legacy = set(model.registry)
        counted = set()
        missing_pairs = 0
        with (
            patch(
                "odorscout_dual.service.verify_accession", side_effect=AssertionError
            ),
            (DATA / "training.tsv").open(encoding="utf8") as stream,
        ):
            for row in csv.DictReader(stream, delimiter="\t"):
                k = row["pair_id"][:64]
                missing_pairs += k not in legacy
                if k in counted:
                    continue
                found, error = model.provenance(sequence(row["sequence"]), "")
                self.assertFalse(error)
                self.assertIn(k, found)
                self.assertEqual(model.training_sources[k]["species"], row["species"])
                counted.add(k)
        self.assertEqual(
            (len(counted), len(counted - legacy), missing_pairs), (273, 118, 1696)
        )
        self.assertEqual(counted, model.training_sources.keys())
        self.assertEqual(model.provenance("A" * 300, "")[1], "Unverified_Source")

    def test_paper_normalization(self):
        z, x, r, s, y = reproduce.inputs(DATA)
        storage = {}
        for key, mat, indices in (("protein", z, r), ("ligand", x, s)):
            reproduce.normalize(mat, indices, key, storage)
        self.assertEqual((len(y), int(y.sum())), (14317, 1382))
        with np.load(reproduce.REF / "normalization.npz", allow_pickle=False) as f:
            self.assertEqual(set(storage), set(f.files))
            for key, arr in storage.items():
                np.testing.assert_array_equal(arr, f[key])

    def test_modified_training_rejected_before_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "training.tsv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "training.tsv"):
                reproduce.run(p, p / "out")
            self.assertFalse((p / "out").exists())

    def test_pinned_sources(self):
        self.assertEqual(
            reproduce.HASHES, json.loads((DATA / "manifest.json").read_bytes())["files"]
        )
