"""Fetch or verify the versioned Kiefer et al. laser ultrasound scans."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
DEPOSIT = "https://zenodo.org/api/records/13828765/files"


@dataclass(frozen=True)
class Scan:
    filename: str
    angle: int
    boundary: str
    sha256: str


def scan_manifest():
    with (ROOT / "data" / "scans.csv").open(encoding="utf-8", newline="") as handle:
        return [Scan(row["filename"], int(row["angle_deg"]), row["boundary"], row["sha256"])
                for row in csv.DictReader(handle)]


def verify_scan(path, scan):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != scan.sha256:
        raise ValueError(f"Checksum mismatch for {path}. Use the versioned Zenodo file.")


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as scratch:
        for scan in scan_manifest():
            destination = directory / scan.filename
            if not destination.exists():
                url = f"{DEPOSIT}/{quote(scan.filename)}/content"
                temporary = Path(scratch) / scan.filename
                with urlopen(url, timeout=60) as source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target)
                verify_scan(temporary, scan)
                temporary.replace(destination)
            else:
                verify_scan(destination, scan)
            print(f"Verified {scan.filename}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("scans"))
    args = parser.parse_args()
    try:
        download(args.data_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
