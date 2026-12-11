"""Verify and extract the exact Figure 5 subset from downloaded UnlearnCanvas data."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from figure5 import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted dataset root containing style folders")
    parser.add_argument("--output", type=Path, default=Path("dataset/canvas10"))
    args = parser.parse_args()
    with (ROOT / "samples.csv").open(newline="") as f:
        samples = list(csv.DictReader(f))
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "subset"
        for row in samples:
            path = Path(row["file"])
            source = args.source / path
            if hashlib.sha256(source.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image does not match the archived dataset: {source}")
            target = staging / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        staging.rename(args.output)
    print(f"Prepared {len(samples)} images in {args.output}")


if __name__ == "__main__":
    main()
