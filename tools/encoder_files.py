"""Verify existing local encoder files. Download is an explicit, separate step."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

RESOURCE = Path(__file__).resolve().parents[1] / "resources" / "download_manifest.json"


def check(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"Size mismatch for {path.name}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def verify(directory, download=False):
    info = json.loads(RESOURCE.read_bytes())
    if download:
        directory.mkdir(parents=True, exist_ok=True)
    target = directory / RESOURCE.name
    if target.exists() and json.loads(target.read_bytes()) != info:
        raise ValueError(
            "This directory has a different manifest. Use a new directory."
        )
    for name, spec in info["files"].items():
        dst = directory / name
        if not dst.exists() and download:
            print(f"Downloading {name}", flush=True)
            url = f"https://huggingface.co/{info['model_id']}/resolve/{info['resolved_revision']}/{name}"
            with TemporaryDirectory(dir=directory) as tmp:
                path = Path(tmp) / name
                with urlopen(url, timeout=180) as response, path.open("xb") as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                check(path, spec)
                path.replace(dst)
        elif not dst.exists():
            raise FileNotFoundError(
                f"Missing {dst}. Use --download on a connected machine."
            )
        else:
            check(dst, spec)
        print(f"Verified {name}")
    if download and not target.exists():
        target.write_bytes(RESOURCE.read_bytes())
    if not target.exists():
        raise FileNotFoundError(
            "Missing download_manifest.json. Copy the matching manifest from resources."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing files from Hugging Face"
    )
    args = parser.parse_args()
    verify(args.directory, args.download)
