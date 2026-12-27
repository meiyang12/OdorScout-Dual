"""HMMER family checks and residue coordinates in the frozen P1 match states."""

import io
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from Bio import AlignIO


def coordinates(aligned, rf, states, seq):
    if (
        len(aligned) != len(rf)
        or "".join(c for c in aligned if c not in ".-").upper() != seq
    ):
        raise ValueError("Profile alignment does not reconstruct the query")
    match_cols = np.flatnonzero([c not in ".-" for c in rf])
    valid = np.array([c not in ".-" for c in aligned])
    raw = np.where(valid, np.cumsum(valid), 0)
    return raw[match_cols[np.asarray(states) - 1]]


def profile(seq, folder, states):
    codes = ["PF02949", "PF08395", "PF13853"]
    hits = {}
    if shutil.which("hmmsearch") and shutil.which("hmmalign"):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "q.fa"
            q.write_text(">query\n" + seq + "\n")
            table = Path(d) / "hits"
            for c in codes:
                subprocess.run(
                    [
                        "hmmsearch",
                        "--noali",
                        "--cpu",
                        "1",
                        "--cut_ga",
                        "--tblout",
                        str(table),
                        str(folder / (c + ".hmm")),
                        str(q),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                for line in table.read_text().splitlines():
                    if line.startswith("query "):
                        hits[c] = float(line.split()[5])
            text = subprocess.check_output(
                ["hmmalign", str(folder / "PF02949.hmm"), str(q)], text=True
            )
    else:
        import pyhmmer as h

        digit = h.easel.TextSequence(name="query", sequence=seq).digitize(
            h.easel.Alphabet.amino()
        )
        for c in codes:
            with h.plan7.HMMFile(folder / (c + ".hmm")) as stream:
                hmm = stream.read()
            found = next(
                h.hmmer.hmmsearch(hmm, [digit], cpus=1, bit_cutoffs="gathering")
            )
            for hit in found.included:
                hits[c] = hit.score
            if c == "PF02949":
                out = h.hmmer.hmmalign(
                    hmm, [digit], all_consensus_cols=True, trim=False
                )
                buf = io.BytesIO()
                out.write(buf, format="stockholm")
                text = buf.getvalue().decode()
    msa = AlignIO.read(io.StringIO(text), "stockholm")
    return hits, coordinates(
        str(msa[0].seq), msa.column_annotations["reference_annotation"], states, seq
    )
