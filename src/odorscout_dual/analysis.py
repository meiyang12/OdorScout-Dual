"""Optional perturbation-based explanations of frozen Dual scores."""

import numpy as np
import torch


@torch.inference_mode()
def receptor_effects(model, sequence, ranking, raw_ligand):
    residues = ranking["_residues"].astype(float)
    features = ranking["_features"]
    positions = ranking["_p1"] - 1
    candidates = np.tile(features, (len(residues), 1))
    # Leave one embedding out of each pool while holding all other embeddings fixed.
    candidates[:, :1280] += (features[:1280] - residues) / (len(residues) - 1)
    if len(positions) > 1:
        candidates[positions, 1280:] += (features[1280:] - residues[positions]) / (
            len(positions) - 1
        )
    elif len(positions) == 1:
        candidates[positions, 1280:] = 0
    ligand = model.transform(raw_ligand.reshape(1, -1), "ligand")
    q = model.transform(np.vstack([features, candidates]), "protein")
    scores = model.score_branches(
        [net.a(q) for net in model.networks], [net.b(ligand) for net in model.networks]
    )
    position_set = set(positions)
    return dict(
        method="Leave-one-embedding-out sensitivity",
        original_score=float(scores[0]),
        positions=[
            dict(
                position=i + 1,
                residue=aa,
                p1=i in position_set,
                score_drop=float(scores[0] - scores[i + 1]),
            )
            for i, aa in enumerate(sequence)
        ],
    )


@torch.inference_mode()
def atom_effects(model, ranking, smiles):
    from rdkit import Chem

    _, canonical, raw = model.molecular_input(smiles)
    mol = Chem.MolFromSmiles(canonical)
    records = []
    edits = [raw]
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        edit = Chem.RWMol(mol)
        edit.RemoveAtom(i)
        modified = edit.GetMol()
        try:
            Chem.SanitizeMol(modified)
            reduced = Chem.MolToSmiles(modified, isomericSmiles=True)
            _, _, values = model.molecular_input(reduced)
            model.transform(values.reshape(1, -1), "ligand")
        except (ValueError, RuntimeError):
            records.append((i, atom.GetSymbol(), None))
            continue
        records.append((i, atom.GetSymbol(), len(edits)))
        edits.append(values)
    prot = model.transform(ranking["_features"].reshape(1, -1), "protein")
    lig = model.transform(np.stack(edits), "ligand")
    scores = model.score_branches(
        [net.a(prot) for net in model.networks], [net.b(lig) for net in model.networks]
    )
    return dict(
        method="Valid single-atom deletion sensitivity",
        canonical_smiles=canonical,
        original_score=float(scores[0]),
        atoms=[
            dict(
                atom_index=i + 1,
                element=symbol,
                score_drop=None if j is None else float(scores[0] - scores[j]),
            )
            for i, symbol, j in records
        ],
    )
