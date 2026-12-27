"""Verify public accessions against submitted sequences with explicit opt-in lookup."""

import gzip
import hashlib
import io
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from xml.etree import ElementTree as ET

import pandas as pd
from Bio import SeqIO

from odorscout_dual.compat.qc.receptor_qc import VECTOR_GENERA, digest

RESEARCH_FAMILIES = frozenset(
    {
        "Drosophilidae",
        "Tephritidae",
        "Bombycidae",
        "Sphingidae",
        "Noctuidae",
        "Tortricidae",
        "Gelechiidae",
        "Papilionidae",
        "Nymphalidae",
        "Pieridae",
        "Plutellidae",
        "Crambidae",
        "Curculionidae",
        "Chrysomelidae",
        "Cerambycidae",
        "Tenebrionidae",
        "Apidae",
        "Formicidae",
        "Aphididae",
        "Miridae",
        "Acrididae",
    }
)


def verified_external():
    path = Path(__file__).with_name("m4_sources.json")
    data = path.read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "f39082a1d63a9fdf7c0b12f63bdfcd233e11671905cffa12524bc3f05fc836dd"
    ):
        raise ValueError("Verified external-source registry checksum mismatch")
    return json.loads(data)


def in_scope(species, lineage, registry):
    return bool(
        species
        and species.split()[0].casefold() not in VECTOR_GENERA
        and (
            species in {v["species"] for v in registry.values()}
            or ("Insecta" in lineage and RESEARCH_FAMILIES.intersection(lineage))
        )
    )


def verify_accession(seq, meta, registry):
    acc = meta.get("accession", "").strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{3,18}\.\d+", acc):
        return None
    url = (
        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?"
        + urllib.parse.urlencode(
            {"db": "protein", "id": acc, "rettype": "gb", "retmode": "text"}
        )
    )
    with urllib.request.urlopen(url, timeout=12) as response:
        record = SeqIO.read(io.StringIO(response.read(2_000_000).decode()), "genbank")
    species = record.annotations["organism"]
    if (
        record.id != acc
        or str(record.seq) != seq
        or not in_scope(species, record.annotations.get("taxonomy", []), registry)
    ):
        return None
    src = next((f for f in record.features if f.type == "source"), None)
    taxa = (
        [
            k.split(":")[1]
            for k in src.qualifiers.get("db_xref", [])
            if k.startswith("taxon:")
        ]
        if src
        else []
    )
    if len(taxa) != 1:
        return None
    return digest(seq), {
        "species": species,
        "taxon_id": taxa[0],
        "accession": acc,
        "origin": url,
        "name": acc,
    }


def authoritative_text(url):
    with urllib.request.urlopen(url, timeout=20) as res:
        return res.read(4_000_000).decode("utf8")


def verified_assemblies(manifest, queries, registry):
    """Match only submitted proteins to an officially checksummed NCBI assembly proteome."""
    frame = pd.read_csv(manifest, sep="\t", dtype=str, keep_default_na=False)
    if not {"assembly_url", "proteome_path"} <= set(frame):
        raise ValueError("Genome manifest requires assembly_url and proteome_path")
    accepted = {}
    issues = []
    for row in frame.itertuples():
        try:
            url = row.assembly_url.rstrip("/")
            match = re.fullmatch(
                r"https://ftp\.ncbi\.nlm\.nih\.gov/genomes/all/(GC[AF])/(\d{3})/(\d{3})/(\d{3})/((GC[AF])_(\d{9})\.\d+_[A-Za-z0-9_.-]+)",
                url,
            )
            if (
                not match
                or match[1] != match[6]
                or "".join(match.groups()[1:4]) != match[7]
            ):
                raise ValueError("Unrecognized NCBI assembly URL")
            prefix = match[5]
            filename = prefix + "_protein.faa.gz"
            # This release assembly was checked against NCBI's assembly report and checksum list.
            if prefix == "GCF_031307605.1_icTriCast1.1":
                pinned = (
                    "6c90a0fc6999198633de8669a8a1c22e",
                    "7070",
                    "Tribolium castaneum",
                )
            elif prefix == "GCF_003254395.2_Amel_HAv3.1":
                pinned = ("392f5344a0432eb55fccfe2b76f92e24", "7460", "Apis mellifera")
            elif prefix == "GCF_023078275.1_LegGlyc_1.1":
                # NCBI checksum and taxonomy from the archived Lgly assembly verification.
                pinned = (
                    "b27c1efb25474cef25babdc940265f3b",
                    "1035111",
                    "Leguminivora glycinivorella",
                )
            else:
                pinned = None
            checks = (
                (pinned[0] + "  ./" + filename)
                if pinned
                else authoritative_text(url + "/md5checksums.txt")
            )
            expected = [
                line.split()[0]
                for line in checks.splitlines()
                if line.split() and line.split()[-1] == "./" + filename
            ]
            if len(expected) != 1:
                raise ValueError("Missing official proteome checksum")
            path = Path(manifest).parent / row.proteome_path
            calc = hashlib.md5()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1048576), b""):
                    calc.update(block)
            if calc.hexdigest() != expected[0]:
                raise ValueError("Proteome checksum mismatch")
            if pinned:
                _, taxid, species = pinned
            else:
                report = authoritative_text(url + "/" + prefix + "_assembly_report.txt")
                tax = re.search(r"^#\s*Taxid:\s*(\d+)\s*$", report, re.M | re.I)
                if not tax:
                    raise ValueError("Missing official taxonomy")
                taxid = tax[1]
                root = ET.fromstring(
                    authoritative_text(
                        "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=taxonomy&id="
                        + taxid
                    )
                )
                species = root.findtext("Taxon/ScientificName", "")
                lineage = (root.findtext("Taxon/Lineage", "")).split("; ")
                if not in_scope(species, lineage, registry):
                    raise ValueError("Assembly taxon outside supported research scope")
            with gzip.open(path, "rt") as stream:
                for protein in SeqIO.parse(stream, "fasta"):
                    rid = digest(str(protein.seq))
                    if rid in queries:
                        previous = accepted.get(rid)
                        aliases = set()
                        if previous and previous["taxon_id"] == taxid:
                            aliases.update(previous.get("aliases", []))
                            aliases.add(previous["accession"])
                        accepted[rid] = {
                            "aliases": sorted(aliases),
                            "species": species,
                            "taxon_id": taxid,
                            "accession": protein.id,
                            "name": protein.id,
                            "origin": url + "/" + filename,
                            "genome_md5": expected[0],
                        }
        except (OSError, ValueError, ET.ParseError) as exc:
            issues.append(str(exc))
    return accepted, issues
