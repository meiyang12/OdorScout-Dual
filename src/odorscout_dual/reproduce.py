"""Rebuild the three published Dual networks from frozen training inputs on CPU."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dual.network import Net

ROOT = Path(__file__).resolve().parent
REF = ROOT / "dual"
HASHES = {
    "training.tsv": "f11083ddee104c36a028e6012710a2a46b02986e95c23630979321b97801c145",
    "evidence.tsv": "655152048ac41aa721770d22c2b672342f1512c20bdc1518e2941b9c7dcb2e6c",
    "paper_inputs.npz": "302e1a2d9cba490c68ea038b2c3d7005ca5ada86f91df4475828782d66f51d82",
}
SEEDS = (57, 107, 157)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs(data):
    for name, expected in HASHES.items():
        require(sha(data / name) == expected, f"Paper input checksum mismatch: {name}")
    index = ROOT / "qc/training_sources.json"
    require(
        sha(index)
        == "3ba8a45f295acd780a9c60bfad612535a787f25ef3a54a2c56c2638faf4285db",
        "Source index mismatch",
    )
    registry = json.loads(index.read_bytes())
    with (data / "training.tsv").open(encoding="utf8", newline="") as fin:
        rows = list(csv.DictReader(fin, delimiter="\t"))
    ids = [hashlib.sha256(row["sequence"].encode("ascii")).hexdigest() for row in rows]
    require(
        set(ids) == set(registry) and len(registry) == 273, "Receptor coverage mismatch"
    )
    for key, row in zip(ids, rows):
        require(
            registry[key]["species"] == row["species"]
            and registry[key]["name"] == row["receptor"]
            and registry[key]["dois"],
            "Training source mismatch",
        )
        require(row["pair_id"] == key + "_" + row["inchikey"], "Pair mismatch")
    pid, r = np.unique(ids, return_inverse=True)
    smiles, s = np.unique([row["smiles"] for row in rows], return_inverse=True)
    y = np.array([int(row["label"]) for row in rows])
    with np.load(data / "paper_inputs.npz", allow_pickle=False) as f:
        require(
            np.array_equal(pid, f["protein_ids"])
            and np.array_equal(smiles, f["ligand_smiles"]),
            "Feature keys mismatch",
        )
        z, x = f["protein"], f["ligand"]
    require(
        z.shape == (273, 2560)
        and x.shape == (564, 217)
        and len(y) == 14317
        and y.sum() == 1382,
        "Dataset shape mismatch",
    )
    return z, x, r, s, y


def audit(data, out):
    _, _, r, s, y = inputs(data)
    records = []
    with (data / "training.tsv").open(encoding="utf8", newline="") as fin:
        for row in csv.DictReader(fin, delimiter="\t"):
            records.append(
                dict(
                    sequence_sha256=row["pair_id"][:64],
                    inchikey=row["inchikey"],
                    label=int(row["label"]),
                )
            )
    report = dict(
        pairs=len(y),
        receptors=len(set(r)),
        molecules=len(set(s)),
        positive=int(y.sum()),
        negative=int(len(y) - y.sum()),
        input_sha256=HASHES["training.tsv"],
        records=records,
        mode="paper training inputs only",
        query_qc_performed=False,
    )
    with out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)


def normalize(mat, ix, side, scales):
    a = mat[np.unique(ix)]
    sd = a.std(0)
    keep = np.isfinite(sd) & (sd > 1e-6)
    mu = a[:, keep].mean(0)
    scales[side + "_mask"] = keep
    scales[side + "_mean"] = mu
    scales[side + "_sd"] = sd[keep]
    return torch.tensor(
        np.clip((mat[:, keep] - mu) / sd[keep], -4, 4), dtype=torch.float32
    )


def fit(seed, u, b, r, s, y):
    target = torch.tensor(y, dtype=torch.float)
    wt = torch.tensor((len(y) - y.sum()) / y.sum(), dtype=torch.float)
    w = torch.ones(len(y), dtype=torch.float)
    torch.manual_seed(seed)
    model = Net(u.shape[1], b.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    for _ in range(12):
        model.train()
        for j in np.array_split(rng.permutation(indices), int(np.ceil(len(y) / 256))):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(u[r[j]], b[s[j]]), target[j], weight=w[j], pos_weight=wt
            )
            loss.backward()
            opt.step()
    return model.eval()


@torch.inference_mode()
def compare(folder, u, b, r, s, scales, require_exact):
    manifest = json.loads((REF / "model_manifest.json").read_bytes())
    for name, key in manifest["files"].items():
        require(sha(REF / name) == key, "Published model checksum mismatch")
    with np.load(REF / "normalization.npz", allow_pickle=False) as f:
        require(set(f.files) == set(scales), "Unexpected normalization fields")
        norm_ok = all(np.array_equal(f[k], a) for k, a in scales.items())
    results = {}
    logits = []
    for seed in SEEDS:
        name = f"dual_{seed}_12.pt"
        scores = []
        states = []
        for directory in (folder, REF):
            m = Net(u.shape[1], b.shape[1])
            state = torch.load(directory / name, weights_only=True, map_location="cpu")
            m.load_state_dict(state, strict=True)
            states.append(state)
            scores.append(m.eval()(u[r], b[s]).numpy())
        logits.append(scores)
        diff = max((states[0][k] - states[1][k]).abs().max().item() for k in states[0])
        results[str(seed)] = dict(
            tensors=len(states[0]),
            max_abs_parameter_error=diff,
            byte_identical=sha(folder / name) == sha(REF / name),
            max_abs_logit_error=float(np.abs(scores[0] - scores[1]).max()),
        )
    a, b0 = np.mean(logits, axis=0)
    exact = norm_ok and all(
        t["max_abs_parameter_error"] == 0 and t["max_abs_logit_error"] == 0
        for t in results.values()
    )
    order_changes = sum(
        not np.array_equal(
            np.argsort(-a[r == idx], kind="stable"),
            np.argsort(-b0[r == idx], kind="stable"),
        )
        for idx in np.unique(r)
    )
    report = dict(
        receptor_lists_with_order_changes=order_changes,
        normalization_byte_identical=sha(folder / "normalization.npz")
        == sha(REF / "normalization.npz"),
        inputs=HASHES,
        exact=exact,
        normalization_equal=norm_ok,
        seeds=results,
        training_pairs=len(a),
        receptors=len(set(r)),
        ligands=len(set(s)),
        ensemble_max_abs_logit_error=float(np.abs(a - b0).max()),
        platform=platform.system(),
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cpu=torch.backends.cpu.get_cpu_capability(),
        threads=torch.get_num_threads(),
    )
    (folder / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps(report, indent=2))
    if not exact and require_exact:
        raise SystemExit(
            "Weights differ on this runtime. See verification.json and docs/reproducibility.md."
        )
    for name in ("network.py", "training_pairs.tsv"):
        shutil.copyfile(REF / name, folder / name)
    manifest["files"] = {name: sha(folder / name) for name in manifest["files"]}
    manifest["status"] = (
        "Exact paper refit" if exact else "Local refit with numerical differences"
    )
    if not exact:
        print(
            "WARNING: Local weights differ from the published weights. Check verification.json."
        )
    for key in ("exact_replay", "max_abs_error", "metadata"):
        manifest.pop(key, None)
    manifest["files"]["training_pairs.tsv"] = sha(folder / "training_pairs.tsv")
    manifest["public_input_sha256"] = HASHES
    (folder / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8"
    )


def run(data, out, require_exact=False):
    torch.set_num_threads(2)
    z, x, r, s, y = inputs(data)
    out.mkdir(parents=True, exist_ok=False)
    scales = {}
    u = normalize(z, r, "protein", scales)
    b = normalize(x, s, "ligand", scales)
    np.savez(out / "normalization.npz", **scales)
    for seed in SEEDS:
        print(f"Training seed {seed} on {len(y)} pairs", flush=True)
        model = fit(seed, u, b, r, s, y)
        torch.save(model.state_dict(), out / f"dual_{seed}_12.pt")
    # No checkpoint or published scaler is read until all three fits are on disk.
    compare(out, u, b, r, s, scales, require_exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--require-exact", action="store_true")
    opts = parser.parse_args()
    run(opts.data, opts.out, opts.require_exact)
