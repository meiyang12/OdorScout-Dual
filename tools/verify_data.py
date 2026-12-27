"""Check public training tables against the shipped index without loading the model."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PACKAGE = ROOT / "src" / "odorscout_dual"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def check(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    require(actual == expected, f"Digest mismatch in {path.name}")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="\t")


def verify(data=DATA, package=PACKAGE):
    manifest = json.loads((data / "manifest.json").read_bytes())
    for name in ("training.tsv", "evidence.tsv", "paper_inputs.npz"):
        check(data / name, manifest["files"][name])
    idx = package / "dual" / "training_pairs.tsv"
    check(idx, manifest["pair_index_sha256"])
    model = json.loads((package / "dual" / "model_manifest.json").read_bytes())
    require(
        manifest["original_table_sha256"] == model["train_sha256"],
        "Research source mismatch",
    )
    source_path = package / "qc/training_sources.json"
    check(source_path, manifest["training_sources_sha256"])
    sources = json.loads(source_path.read_bytes())
    source_dois = {k: set() for k in sources}
    registry = set(json.loads((package / "qc/registry.json").read_bytes()))
    registry.update(json.loads((package / "compat/qc/m4_sources.json").read_bytes()))
    registry.update(sources)
    labels, grades, receptors, compounds, species = {}, Counter(), set(), set(), set()
    for n, (pair, row) in enumerate(
        zip(rows(idx), rows(data / "training.tsv"), strict=True), 2
    ):
        key = hashlib.sha256(row["sequence"].encode("ascii")).hexdigest()
        compound = row["inchikey"]
        pair_id = key + "_" + compound
        require(
            (key, compound) == (pair["sequence_sha256"], pair["inchikey"]),
            f"Pair mismatch at line {n}",
        )
        require(
            row["pair_id"] == pair_id and pair_id not in labels,
            f"Invalid pair ID at line {n}",
        )
        require(
            row["label"] in {"0", "1"} and row["smiles"] and row["sequence"],
            f"Incomplete row {n}",
        )
        source = sources.get(key, {})
        require(
            source.get("name") == row["receptor"]
            and source.get("species") == row["species"],
            f"Unregistered training record {n}",
        )
        labels[pair_id] = row["label"]
        receptors.add(key)
        compounds.add(compound)
        species.add(row["species"])
        grades[row["grade"]] += 1
    evidence, covered, dois, by_source = set(), set(), set(), Counter()
    for n, row in enumerate(rows(data / "evidence.tsv"), 2):
        key = row["pair_id"]
        require(row["evidence_id"] not in evidence, f"Duplicate evidence at line {n}")
        require(row["doi"].startswith("10."), f"Invalid DOI at line {n}")
        require(labels.get(key) == row["pair_label"], f"Evidence mismatch at line {n}")
        source_dois[key[:64]].add(row["doi"])
        evidence.add(row["evidence_id"])
        covered.add(key)
        dois.add(row["doi"])
        by_source[row["source"]] += 1
    require(covered == labels.keys(), "Incomplete evidence coverage")
    require(
        len(receptors) == 273 and receptors == sources.keys() and receptors <= registry,
        "Incomplete offline registry",
    )
    require(
        all(sorted(v) == sources[k]["dois"] for k, v in source_dois.items()),
        "Source DOI mismatch",
    )
    totals = Counter(labels.values())
    results = dict(
        pairs=len(labels),
        receptors=len(receptors),
        compounds=len(compounds),
        species=len(species),
        positive=totals["1"],
        negative=totals["0"],
        grade=dict(grades),
        evidence=len(evidence),
        doi=len(dois),
        by_source=dict(by_source),
        offline_registry_intersection=len(registry & receptors),
    )
    require(results == manifest["counts"], "Data counts disagree with the manifest")
    return results


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
