"""Materialize the verified public WFDB subset, from a local archive or LUDB 1.0.1."""
import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def prepare(source):
    rows = list(csv.DictReader((DATA / "sources.csv").open(encoding="utf-8-sig")))
    assert len(rows) == 800 and len(set(r["name"] for r in rows)) == 800
    archive = ZipFile(source) if source.is_file() else None
    names = archive.namelist() if archive else []
    try:
        for r in rows:
            name, split = r["name"], r["split"]
            if Path(name).name != name or split not in ("LUDB60", "LUDB140"):
                raise ValueError(name)
            out = DATA / split / "data" / name
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == r["sha256"]:
                continue
            if archive:
                matches = [p for p in names if p.split("/")[-1] == name]
                if len(matches) != 1:
                    raise ValueError(f"Expected one member for {name}")
                content = archive.read(matches[0])
            else:
                content = (source / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != r["sha256"]:
                raise ValueError(f"Expected original LUDB 1.0.1 bytes for {name}")
            if out.exists():
                raise FileExistsError(f"Will not overwrite a different file: {out}")
            out.write_bytes(content)
    finally:
        if archive:
            archive.close()
    print("LUDB 1.0.1 | 200 records | 800/800 files verified | 60 + 140 | 500 Hz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", type=Path, default=DATA / "ludb-signals.zip",
                        help="Course zip, original LUDB zip, or original data/ directory")
    prepare(parser.parse_args().source)
