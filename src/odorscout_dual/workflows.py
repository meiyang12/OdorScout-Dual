"""Local training and independent-validation commands for OdorScout Dual."""

import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from odorscout_dual.service import ROOT, VERSION, digest, sequence


def batch(model, path, out):
    with (
        path.open(encoding="utf-8-sig", newline="") as source,
        out.open("x", encoding="utf-8", newline="") as target,
    ):
        reader = csv.DictReader(source, delimiter="\t")
        if not {"sequence", "smiles"} <= set(reader.fieldnames or []):
            raise ValueError("The pair table requires sequence and smiles columns.")
        fields = ["row", "query_id", "status", "inchikey", "score", "rank"]
        writer = csv.DictWriter(target, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for i, row in enumerate(reader, 1):
            prefix = {"row": i, "query_id": row.get("query_id") or str(i)}
            # Prevent a submitted row label from becoming a spreadsheet formula.
            if prefix["query_id"].startswith(("=", "+", "-", "@", "\t", "\r")):
                prefix["query_id"] = "'" + prefix["query_id"]
            try:
                seq = sequence(row["sequence"])
                score = model.custom_pair(
                    seq, (row.get("accession") or "").strip(), row["smiles"], False
                )
                if not score["eligible"]:
                    writer.writerow(dict(prefix, status=score["status"]))
                    continue
                n = score["molecule"]
                result = dict(
                    prefix,
                    status="Pass",
                    inchikey=n["inchikey"],
                    score=n["dual_logit"],
                    rank=n.get("rank", n.get("placement")),
                )
                writer.writerow(result)
            except ValueError as exc:
                writer.writerow(dict(prefix, status=str(exc)))


def read_pairs(model, path):
    reactions = {}
    proteins = {}
    ligands = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if not {"sequence", "smiles", "label"} <= set(reader.fieldnames or []):
            raise ValueError(
                "The pair table requires sequence, smiles and label columns."
            )
        for line, row in enumerate(reader, 2):
            seq = sequence(row["sequence"])
            accession = (row.get("accession") or "").strip()
            receptor = digest(seq)
            rank = model.rank(seq, accession)
            if not rank["eligible"]:
                raise ValueError(f"Line {line}: {rank['status']}")
            if row["label"] not in ("0", "1"):
                raise ValueError(f"Line {line}: label must be 0 or 1.")
            key, _, raw = model.molecular_input(row["smiles"])
            pair = (receptor, key)
            if pair in reactions:
                raise ValueError(f"Line {line}: duplicate receptor–molecule pair.")
            proteins.setdefault(receptor, rank["_features"])
            ligands.setdefault(key, raw)
            reactions[pair] = int(row["label"])
    if set(reactions.values()) != {0, 1}:
        raise ValueError("Supply both positive and negative experiment labels.")
    return reactions, proteins, ligands


def matrix(features):
    keys = list(features)
    return {k: i for i, k in enumerate(keys)}, np.stack([features[k] for k in keys])


def prepare(model, path, out):
    rows, proteins, ligands = read_pairs(model, path)
    result = dict(
        pairs=len(rows),
        receptors=len(proteins),
        molecules=len(ligands),
        positive=sum(rows.values()),
        negative=len(rows) - sum(rows.values()),
        input_sha256=hashfile(path),
        records=[
            dict(sequence_sha256=r, inchikey=m, label=y) for (r, m), y in rows.items()
        ],
    )
    with out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)


def training_scale(data, side, storage):
    sd = data.std(0)
    mask = np.isfinite(sd) & (sd > 1e-6)
    if not mask.any():
        raise ValueError(
            f"Training {side} features require at least two distinct inputs."
        )
    storage[side + "_mask"] = mask
    storage[side + "_mean"] = data[:, mask].mean(0)
    storage[side + "_sd"] = sd[mask]
    return torch.tensor(
        ((data[:, mask] - storage[side + "_mean"]) / sd[mask]).clip(-4, 4),
        dtype=torch.float32,
    )


def hashfile(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def train(model, path, out):
    reactions, proteins, ligands = read_pairs(model, path)
    rmap, p = matrix(proteins)
    cmap, c = matrix(ligands)
    r = np.array([rmap[k] for k, _ in reactions])
    m = np.array([cmap[k] for _, k in reactions])
    y = torch.tensor(list(reactions.values()), dtype=torch.float32)
    pos_weight = (len(y) - y.sum()) / y.sum()
    normalizer = {}
    a = training_scale(p, "protein", normalizer)
    b = training_scale(c, "ligand", normalizer)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as root:
        staged = Path(root) / "model"
        staged.mkdir()
        seeds = [57, 107, 157]
        for seed in seeds:
            torch.manual_seed(seed)
            network = model.network_type(a.shape[1], b.shape[1])
            optimizer = torch.optim.AdamW(
                network.parameters(), lr=0.001, weight_decay=0.02
            )
            rng = np.random.default_rng(seed)
            network.train()
            for _ in range(12):
                for ix in np.array_split(
                    rng.permutation(len(y)), int(np.ceil(len(y) / 256))
                ):
                    optimizer.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        network(a[r[ix]], b[m[ix]]), y[ix], pos_weight=pos_weight
                    )
                    loss.backward()
                    optimizer.step()
            torch.save(network.state_dict(), staged / f"dual_{seed}_12.pt")
        np.savez(staged / "normalization.npz", **normalizer)
        shutil.copy2(ROOT / "dual/network.py", staged / "network.py")
        with (staged / "training_pairs.tsv").open(
            "w", encoding="utf-8", newline=""
        ) as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(("sequence_sha256", "inchikey"))
            w.writerows(reactions)
        manifest = dict(
            algorithm="Dual",
            version=VERSION,
            status="locally fitted research model",
            seeds=seeds,
            epochs=12,
            clip=[-4, 4],
            input_dimensions=[a.shape[1], b.shape[1]],
            descriptors=model.descriptor_order,
            rdkit=model.rdkit_version,
            train_sha256=hashfile(path),
            training_pairs=len(y),
            training_positive=int(y.sum()),
            files={p.name: hashfile(p) for p in staged.iterdir()},
        )
        (staged / "model_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        if out.exists():
            raise ValueError("Training destination already exists.")
        staged.rename(out)


@torch.inference_mode()
def validate(model, path, out, training_pairs=None, holdout="pair"):
    reactions, proteins, ligands = read_pairs(model, path)
    known = training_pairs or (model.model_dir / "training_pairs.tsv")
    if not known.is_file():
        raise ValueError(
            "Supply a training-pair index to verify the requested holdout."
        )
    with known.open(encoding="utf-8-sig", newline="") as f:
        items = csv.DictReader(f, delimiter="\t")
        if not {"sequence_sha256", "inchikey"} <= set(items.fieldnames or []):
            raise ValueError(
                "Training-pair index requires sequence_sha256 and inchikey columns."
            )
        prior = {(r["sequence_sha256"], r["inchikey"]) for r in items}
    prior_receptors = {r for r, _ in prior}
    prior_ligands = {m for _, m in prior}
    overlap = len(prior.intersection(reactions))
    shared_r = len(prior_receptors.intersection(proteins))
    shared_m = len(prior_ligands.intersection(ligands))
    if (
        overlap
        or (holdout in ("receptor", "double") and shared_r)
        or (holdout in ("ligand", "double") and shared_m)
    ):
        raise ValueError(
            f"Holdout overlap: {overlap} pairs, {shared_r} receptors, {shared_m} ligands."
        )
    rmap, p = matrix(proteins)
    cmap, c = matrix(ligands)
    ri = np.array([rmap[k] for k, _ in reactions])
    ci = np.array([cmap[k] for _, k in reactions])
    pa = model.transform(p, "protein")
    ca = model.transform(c, "ligand")
    value = model.score_branches(
        [net.a(pa)[ri] for net in model.networks],
        [net.b(ca)[ci] for net in model.networks],
    )
    y = np.array(list(reactions.values()))
    metrics = dict(
        holdout=holdout,
        n=len(y),
        positive=int(y.sum()),
        pooled_ap=float(average_precision_score(y, value)),
        pooled_auroc=float(roc_auc_score(y, value)),
        exact_pair_overlap=overlap,
        exact_receptor_overlap=shared_r,
        exact_ligand_overlap=shared_m,
    )
    subset = [ri == i for i in np.unique(ri)]
    mixed = [m for m in subset if len(np.unique(y[m])) == 2]
    metrics["mixed_receptors"] = len(mixed)
    if mixed:
        metrics["mean_per_receptor_ap"] = float(
            np.mean([average_precision_score(y[m], value[m]) for m in mixed])
        )
        metrics["mean_per_receptor_auroc"] = float(
            np.mean([roc_auc_score(y[m], value[m]) for m in mixed])
        )
    results = []
    for (r, m), label, score in zip(reactions, y, value, strict=True):
        row = dict(
            sequence_sha256=r, inchikey=m, label=int(label), dual_logit=float(score)
        )
        results.append(row)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(
            dict(metrics=metrics, predictions=results),
            stream,
            indent=2,
            allow_nan=False,
        )
