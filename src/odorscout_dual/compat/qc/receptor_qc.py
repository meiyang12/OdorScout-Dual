"""Check input chemistry-free sequence provenance and receptor family before scoring."""

import hashlib

from Bio.Align import PairwiseAligner, substitution_matrices

ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
VECTOR_GENERA = frozenset(
    "aedes anopheles culex glossina mansonia haemagogus sabethes phlebotomus lutzomyia simulium chrysops culicoides".split()
)


def digest(seq):
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def global_aligner():
    return PairwiseAligner(
        mode="global",
        substitution_matrix=substitution_matrices.load("BLOSUM62"),
        open_gap_score=-10,
        extend_gap_score=-0.5,
    )


def identity(aligner, seq, ref):
    if seq == ref:
        return 1.0
    alignment = aligner.align(seq, ref)[0]
    return alignment.counts().identities / alignment.length


def evaluate(seq, metadata, registry, vector_identity, orco_identity, hits):
    reasons = []
    if not seq or set(seq) - ALPHABET:
        reasons.append("Invalid_Sequence")
    if len(seq) < 200:
        reasons.append("Truncated_Warning")
    if len(seq) > 700:
        reasons.append("Length_Warning")
    if len(seq) > 1022:
        reasons.append("Encoder_Context_Limit")
    name = metadata.get("species", "").strip().casefold()
    known = registry.get(digest(seq)) if seq.isascii() else None
    if name.split()[:1] and name.split()[0] in VECTOR_GENERA or vector_identity >= 0.90:
        reasons.append("Vector_Scope_Block")
    if not known:
        reasons.append("Unverified_Source")
    else:
        for key in ("species", "taxon_id", "accession"):
            claim = str(metadata.get(key, "")).strip().casefold()
            actual = str(known.get(key, "")).strip().casefold()
            allowed = {actual}
            if key == "accession":
                allowed.update(str(v).casefold() for v in known.get("aliases", ()))
            if claim and claim not in allowed:
                reasons.append("Source_Mismatch")
                break
        if known["species"].split()[0].casefold() in VECTOR_GENERA:
            reasons.append("Vector_Scope_Block")
    if orco_identity >= 0.55:
        reasons.append("Orco_Warning")
    family = max(hits, key=hits.get) if hits else None
    if family != "PF02949":
        reasons.append(
            {"PF08395": "GR_Warning", "PF13853": "GPCR_Warning"}.get(
                family, "OR_Profile_Unconfirmed"
            )
        )
    reasons = list(dict.fromkeys(reasons))
    return {
        "length": len(seq),
        "status": "|".join(reasons) or "Pass",
        "eligible": not any(r != "Length_Warning" for r in reasons),
        "species": (known or {}).get("species", ""),
        "accession": (known or {}).get("accession", ""),
        "taxon_id": (known or {}).get("taxon_id", ""),
        "max_vector_identity": vector_identity,
        "max_orco_identity": orco_identity,
        "family": family or "",
    }
