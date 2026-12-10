"""Verify and restore the compact, frozen prediction inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def restore(tasks: set[str] | None = None) -> int:
    index = json.loads((ROOT / "assets/inputs/index.json").read_text())
    count = 0
    for item in index:
        task = Path(item["archive"]).name.removesuffix(".tar.gz")
        if tasks and task not in tasks and task != "molecular_exclusions":
            continue
        path = ROOT / item["archive"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path.name}")
        expected = {m["path"]: m for m in item["members"]}
        with tarfile.open(path, "r:gz") as archive:
            actual = archive.getmembers()
            if {m.name for m in actual} != set(expected) or len(actual) != len(expected):
                raise ValueError(f"Archive member mismatch: {path.name}")
            for member in actual:
                rel = PurePosixPath(member.name)
                if not member.isfile() or rel.is_absolute() or ".." in rel.parts or "\\" in member.name:
                    raise ValueError(f"Unsafe archive member: {member.name}")
                content = archive.extractfile(member).read()
                if hashlib.sha256(content).hexdigest() != expected[member.name]["sha256"]:
                    raise ValueError(f"Member checksum mismatch: {member.name}")
                target = (ROOT / member.name).resolve()
                if not target.is_relative_to(ROOT.resolve()):
                    raise ValueError(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="*", help="Optional endpoint aliases, e.g. TDC22_AMES")
    args = parser.parse_args()
    print(json.dumps({"restored_csv_files": restore(set(args.tasks) if args.tasks else None)}))
