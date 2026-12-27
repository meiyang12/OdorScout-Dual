"""Command-line prediction using the frozen OdorScout Dual ensemble."""

import argparse
import csv
import hashlib
import json
import os
import re
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import gettempdir
from threading import Lock
from time import perf_counter
from urllib.error import URLError

import numpy as np
import torch

from odorscout_dual.compat.features.query_encoder import Encoder
from odorscout_dual.compat.features.query_profile import profile
from odorscout_dual.compat.qc.provenance import verified_external, verify_accession
from odorscout_dual.compat.qc.receptor_qc import (
    ALPHABET,
    VECTOR_GENERA,
    digest,
    evaluate,
    global_aligner,
    identity,
)

ROOT = Path(__file__).resolve().parent
ESM = Path(os.environ.get("ODORSCOUT_ESM_DIR", "/models/esm2"))
VERSION = "1.0.0"
LOCK = Lock()


def read_json(path):
    return json.loads(path.read_bytes())


def verify_files(directory, files):
    for name, expected in files.items():
        with (directory / name).open("rb") as stream:
            digest_ = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest_.update(chunk)
            if digest_.hexdigest() != expected:
                raise ValueError(f"Checksum mismatch: {name}")


def sequence(text):
    if not isinstance(text, str):
        raise ValueError("Missing sequence")
    lines = text.strip().splitlines()
    if lines and lines[0].startswith(">"):
        lines.pop(0)
    result = "".join("".join(lines).split()).upper()
    if not 200 <= len(result) <= 1022 or set(result) - ALPHABET:
        raise ValueError("Enter one protein FASTA with 200–1,022 standard amino acids.")
    return result


class Dual:
    def __init__(self, esm=ESM, model_dir=None):
        os.environ.setdefault("HF_HOME", str(Path(gettempdir()) / "odorscout-hf"))
        torch.set_num_threads(int(os.environ.get("ODORSCOUT_THREADS", "4")))
        bundle = model_dir or ROOT / "dual"
        manifest = read_json(bundle / "model_manifest.json")
        if manifest["algorithm"] != "Dual" or manifest["seeds"] != [57, 107, 157]:
            raise ValueError("Unsupported frozen model")
        verify_files(bundle, manifest["files"])
        verify_files(ROOT, read_json(ROOT / "input_checksums.json"))
        spec = spec_from_file_location("dual_network", ROOT / "dual/network.py")
        network = module_from_spec(spec)
        spec.loader.exec_module(network)
        self.network_type = network.Net
        self.model_dir = bundle
        self.networks = []
        for seed in manifest["seeds"]:
            net = network.Net(*manifest["input_dimensions"])
            path = bundle / f"dual_{seed}_{manifest['epochs']}.pt"
            net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
            self.networks.append(net.eval())
        with np.load(bundle / "normalization.npz", allow_pickle=False) as normalization:
            self.normalization = dict(normalization)
        self.bounds = manifest["clip"]
        self.descriptor_order = manifest["descriptors"]
        self.rdkit_version = manifest["rdkit"]
        self.library = read_json(ROOT / "candidate_library.json")
        molecules = np.load(ROOT / "candidate_features.npy", allow_pickle=False)
        if (
            len(self.library) != len(molecules)
            or len({x["inchikey"] for x in self.library}) != 5193
        ):
            raise ValueError("Candidate library does not match its feature matrix")
        mask = self.normalization["ligand_mask"]
        self.molecule_features = molecules
        self.descriptors = np.asarray(manifest["descriptors"])[mask].tolist()
        self.ligand_values = molecules[:, mask]
        self.ligand_input = self.transform(molecules, "ligand")
        self.ligand_index = {row["inchikey"]: i for i, row in enumerate(self.library)}
        with torch.inference_mode():
            self.ligand_branches = [net.b(self.ligand_input) for net in self.networks]
        self.qc = ROOT / "qc"
        self.registry = read_json(self.qc / "registry.json")
        self.training_sources = read_json(self.qc / "training_sources.json")
        for rid, record in verified_external().items():
            self.registry.setdefault(rid, record)
        self.orcos = read_json(self.qc / "orco.json")
        self.vectors = read_json(self.qc / "vectors.json")
        self.states = read_json(self.qc / "p1_states.json")
        self.aligner = global_aligner()
        self.esm = esm
        self.encoder = None

    def transform(self, data, side):
        norm = self.normalization
        selected = data[:, norm[side + "_mask"]]
        values = (selected - norm[side + "_mean"]) / norm[side + "_sd"]
        if not np.isfinite(values).all():
            raise ValueError("Invalid Dual input features")
        return torch.tensor(values.clip(*self.bounds), dtype=torch.float32)

    @torch.inference_mode()
    def score(self, features):
        protein = self.transform(features.reshape(1, -1), "protein")
        return self.score_branches(
            [net.a(protein) for net in self.networks], self.ligand_branches
        )

    @torch.inference_mode()
    def score_branches(self, proteins, ligands):
        logits = []
        for net, protein, ligand in zip(self.networks, proteins, ligands, strict=True):
            count = max(len(protein), len(ligand))
            prot = protein.expand(count, -1)
            ligand = ligand.expand(count, -1)
            logits.append(
                net.c(torch.cat((prot, ligand, prot * ligand), dim=1)).flatten().numpy()
            )
        return np.mean(logits, axis=0)

    def molecular_input(self, smiles):
        from rdkit import Chem, rdBase
        from rdkit.Chem import Descriptors

        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1 or not mol.GetNumAtoms():
            raise ValueError("Enter a valid single-molecule SMILES.")
        key = Chem.MolToInchiKey(mol)
        if not re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", key):
            raise ValueError("Could not determine a unique molecular key.")
        if key == "UWCCKVJVOHTHAF-UHFFFAOYSA-N":
            raise ValueError(
                "VUAA1 is a co-receptor control excluded from this candidate workflow."
            )
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
        if key in self.ligand_index:
            return key, canonical, self.molecule_features[self.ligand_index[key]]
        descriptors = dict(Descriptors.descList)
        if (
            rdBase.rdkitVersion != self.rdkit_version
            or list(descriptors) != self.descriptor_order
        ):
            raise RuntimeError("RDKit does not match the frozen descriptor contract")
        return key, canonical, np.asarray([fn(mol) for fn in descriptors.values()])

    @lru_cache(maxsize=128)
    def explain(self, seq, accession, inchikey):
        ranking = self.rank(seq, accession)
        if not ranking["eligible"]:
            return {"eligible": False, "status": ranking["status"]}
        index = self.ligand_index[inchikey]
        chosen = next(row for row in ranking["results"] if row["inchikey"] == inchikey)
        return self.explain_ligand(ranking["_features"], index, chosen)

    @torch.inference_mode()
    def explain_ligand(self, features, index, chosen):
        return self.explain_descriptors(
            features,
            self.ligand_input[index : index + 1].numpy(),
            self.ligand_values[index],
            chosen,
        )

    @lru_cache(maxsize=64)
    @torch.inference_mode()
    def custom_pair(self, seq, accession, smiles, explained):
        ranking = self.rank(seq, accession)
        if not ranking["eligible"]:
            return {"eligible": False, "status": ranking["status"]}
        key, canonical, raw = self.molecular_input(smiles)
        if key in self.ligand_index:
            if explained:
                return self.explain(seq, accession, key)
            row = next(row for row in ranking["results"] if row["inchikey"] == key)
            return {"eligible": True, "model_version": VERSION, "molecule": row}
        ligand = self.transform(raw.reshape(1, -1), "ligand")
        protein = self.transform(ranking["_features"].reshape(1, -1), "protein")
        score = float(
            self.score_branches(
                [net.a(protein) for net in self.networks],
                [net.b(ligand) for net in self.networks],
            )[0]
        )
        placement = 1 + sum(
            (
                r["dual_logit"] > score
                or r["dual_logit"] == score
                and r["inchikey"] < key
            )
            for r in ranking["results"]
        )
        row = dict(
            compound=canonical,
            inchikey=key,
            category="Custom molecule",
            dual_logit=score,
            placement=placement,
            comparison_size=len(self.library) + 1,
        )
        if not explained:
            return {"eligible": True, "model_version": VERSION, "molecule": row}
        return self.explain_descriptors(
            ranking["_features"],
            ligand.numpy(),
            raw[self.normalization["ligand_mask"]],
            row,
        )

    @torch.inference_mode()
    def explain_descriptors(self, features, query, raw, chosen):
        import shap

        seed, reference_count, permutations = 297, 32, 8
        ref_ids = np.random.default_rng(seed).choice(
            len(self.library), reference_count, replace=False
        )
        normalized = self.ligand_input.numpy()
        background = normalized[ref_ids]
        protein = self.transform(features.reshape(1, -1), "protein")
        protein_branches = [net.a(protein) for net in self.networks]

        def score_ligands(rows):
            x = torch.as_tensor(rows, dtype=torch.float32)
            return self.score_branches(
                protein_branches, [net.b(x) for net in self.networks]
            )

        masker = shap.maskers.Independent(background, max_samples=reference_count)
        explainer = shap.PermutationExplainer(
            score_ligands, masker, feature_names=self.descriptors, seed=seed
        )
        explanation = explainer(
            query, max_evals=(2 * len(self.descriptors) + 1) * permutations, silent=True
        )
        values = explanation.values[0].astype(float)
        baseline = float(explanation.base_values[0])
        observed = float(score_ligands(query)[0])
        error = abs(observed - baseline - values.sum())
        if (
            error > 2e-5
            or abs(chosen["dual_logit"] - observed) > 2e-5
            or not np.isfinite(values).all()
        ):
            raise ValueError("SHAP reconstruction did not match the frozen Dual score")
        contributions = sorted(
            (
                {"feature": label, "value": float(raw), "shap_logit": float(phi)}
                for label, raw, phi in zip(self.descriptors, raw, values, strict=True)
            ),
            key=lambda r: (-abs(r["shap_logit"]), r["feature"]),
        )
        return dict(
            eligible=True,
            model_version=VERSION,
            molecule=chosen,
            method="Permutation SHAP",
            background="Fixed sample from the 5,193-candidate library",
            background_size=reference_count,
            permutations=permutations,
            baseline_logit=baseline,
            dual_logit=observed,
            reconstruction_error=float(error),
            contributions=contributions,
        )

    def provenance(self, seq, accession):
        rid = digest(seq)
        record = self.registry.get(rid)
        # Exact matches only. The public accession lookup keeps its original scope.
        if not record and rid in self.training_sources:
            record = dict(
                self.training_sources[rid],
                accession="",
                taxon_id="",
                origin="iORAtlas training evidence",
            )
        meta = {"accession": accession}
        if record and record["species"].split()[0].casefold() in VECTOR_GENERA:
            return None, "Outside_research_scope"
        if not record and accession:
            result = verify_accession(seq, meta, self.registry)
            if result:
                matched, record = result
                assert matched == rid
        if not record:
            return None, "Unverified_Source"
        return {rid: record}, ""

    @lru_cache(maxsize=64)
    def rank(self, seq, accession):
        start = perf_counter()
        registry, error = self.provenance(seq, accession)
        if error:
            return {"eligible": False, "status": error, "results": []}

        # The upper bound by relative length cannot omit a blocking global alignment.
        def max_identity(rows, cutoff):
            return max(
                (
                    identity(self.aligner, seq, s)
                    for s in rows
                    if min(len(seq), len(s)) / max(len(seq), len(s)) >= cutoff
                ),
                default=0.0,
            )

        vg = max_identity(self.vectors, 0.90)
        og = max_identity(self.orcos, 0.55)
        if vg >= 0.90:
            return {
                "eligible": False,
                "status": "Outside_research_scope",
                "results": [],
            }
        hits, positions = profile(seq, self.qc, self.states)
        quality = evaluate(seq, {"accession": accession}, registry, vg, og, hits)
        if not quality["eligible"]:
            return {"eligible": False, "status": quality["status"], "results": []}
        before_encode = perf_counter()
        model_load = 0
        if self.encoder is None:
            self.encoder = Encoder(self.esm, torch.device("cpu"))
            model_load = perf_counter() - before_encode
        encode_start = perf_counter()
        mean, residues = self.encoder(seq)
        placed = positions[positions > 0]
        pocket = residues[placed - 1].sum(0, dtype=float) / max(1, len(placed))
        before_score = perf_counter()
        features = np.r_[mean.astype(float), pocket]
        scores = self.score(features)
        order = sorted(
            range(len(scores)), key=lambda i: (-scores[i], self.library[i]["inchikey"])
        )
        results = [
            dict(self.library[i], rank=n, dual_logit=float(scores[i]))
            for n, i in enumerate(order, 1)
        ]
        return dict(
            eligible=True,
            status=quality["status"],
            species=quality["species"],
            accession=quality["accession"],
            residues=len(seq),
            candidates=len(results),
            timings=dict(
                qc_s=before_encode - start,
                model_load_s=model_load,
                encode_s=before_score - encode_start,
                rank_s=perf_counter() - before_score,
            ),
            results=results,
            _features=features,
            _residues=residues,
            _p1=placed,
        )


def cli():
    parser = argparse.ArgumentParser(
        prog="odorscout-dual", description="OdorScout Dual prediction and explanation"
    )
    parser.add_argument(
        "--version",
        action="version",
        version="OdorScout Dual 1.0.1 (paper model 1.0.0)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser(
        "reproduce", help="Refit and verify the paper model on CPU"
    )
    replay.add_argument("--data", type=Path, required=True)
    replay.add_argument("--out", type=Path, required=True)
    replay.add_argument(
        "--require-exact",
        action="store_true",
        help="Exit with an error on any parameter or score difference",
    )
    for command in ("rank", "pair"):
        sub = commands.add_parser(command)
        sub.add_argument("--fasta", type=Path, required=True)
        sub.add_argument("--accession", default="")
        sub.add_argument("--out", type=Path, required=True)
        sub.add_argument("--esm-dir", type=Path, default=ESM)
        sub.add_argument("--model-dir", type=Path)
        if command == "pair":
            molecule = sub.add_mutually_exclusive_group(required=True)
            molecule.add_argument("--inchikey")
            molecule.add_argument("--smiles")
            sub.add_argument("--shap", action="store_true")
            sub.add_argument("--receptor-effects", action="store_true")
            sub.add_argument(
                "--atom-effects", action="store_true", help="Requires --smiles"
            )
    for command in ("batch", "prepare", "train", "validate"):
        sub = commands.add_parser(command)
        sub.add_argument("--pairs", required=True, type=Path)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--esm-dir", type=Path, default=ESM)
        if command == "validate":
            sub.add_argument("--model-dir", type=Path)
            sub.add_argument(
                "--training-pairs",
                type=Path,
                help="Reject exact receptor–compound overlap",
            )
            sub.add_argument(
                "--holdout",
                choices=("pair", "receptor", "ligand", "double"),
                default="pair",
            )
        if command == "batch":
            sub.add_argument("--model-dir", type=Path)
    options = parser.parse_args()
    if options.out.exists():
        parser.error("Output path already exists.")
    try:
        if options.command == "reproduce":
            from .reproduce import run

            return run(options.data, options.out, options.require_exact)
        if (
            options.command in ("prepare", "train")
            and options.pairs.name == "training.tsv"
        ):
            from .reproduce import HASHES, run, sha, audit

            if sha(options.pairs) == HASHES["training.tsv"]:
                print("Published table detected. Using archived training features.")
                if options.command == "prepare":
                    return audit(options.pairs.parent, options.out)
                return run(options.pairs.parent, options.out)
        esm_manifest = read_json(options.esm_dir / "download_manifest.json")
        verify_files(
            options.esm_dir, {k: v["sha256"] for k, v in esm_manifest["files"].items()}
        )
        model = Dual(options.esm_dir, getattr(options, "model_dir", None))
        if options.command in ("batch", "prepare", "train", "validate"):
            from odorscout_dual.workflows import batch, prepare, train, validate

            if options.command == "batch":
                batch(model, options.pairs, options.out)
            elif options.command == "prepare":
                prepare(model, options.pairs, options.out)
            elif options.command == "train":
                train(model, options.pairs, options.out)
            else:
                validate(
                    model,
                    options.pairs,
                    options.out,
                    options.training_pairs,
                    options.holdout,
                )
            return
        seq = sequence(options.fasta.read_text(encoding="utf-8-sig"))
        if (
            options.command == "pair"
            and options.inchikey
            and options.inchikey not in model.ligand_index
        ):
            parser.error("InChIKey is not present in the candidate library.")
        rank = model.rank(seq, options.accession.strip())
    except (OSError, ValueError, URLError) as exc:
        parser.error(str(exc))
    if not rank["eligible"]:
        parser.error(rank["status"])
    try:
        custom = (
            model.custom_pair(
                seq, options.accession.strip(), options.smiles, options.shap
            )
            if options.command == "pair" and options.smiles
            else None
        )
    except ValueError as exc:
        parser.error(str(exc))
    if options.command == "pair":
        if options.atom_effects and not options.smiles:
            parser.error("--atom-effects requires --smiles.")
        try:
            result = custom or (
                model.explain(seq, options.accession.strip(), options.inchikey)
                if options.shap
                else {
                    "eligible": True,
                    "model_version": VERSION,
                    "molecule": next(
                        r for r in rank["results"] if r["inchikey"] == options.inchikey
                    ),
                }
            )
            if options.receptor_effects or options.atom_effects:
                from odorscout_dual.analysis import atom_effects, receptor_effects

                if options.receptor_effects:
                    raw = (
                        model.molecular_input(options.smiles)[2]
                        if options.smiles
                        else model.molecule_features[
                            model.ligand_index[options.inchikey]
                        ]
                    )
                    result = {
                        **result,
                        "receptor_effects": receptor_effects(model, seq, rank, raw),
                    }
                if options.atom_effects:
                    result = {
                        **result,
                        "atom_effects": atom_effects(model, rank, options.smiles),
                    }
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    with options.out.open("x", encoding="utf-8", newline="") as stream:
        if options.command == "rank":
            writer = csv.DictWriter(
                stream, fieldnames=list(rank["results"][0]), delimiter="\t"
            )
            writer.writeheader()
            writer.writerows(rank["results"])
        else:
            json.dump(result, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    cli()
