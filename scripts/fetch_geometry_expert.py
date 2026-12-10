"""Fetch the pinned upstream SCAGE source and optional pretrained weights."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "578236f0995190095a681aba19498b392c42f8cf"
WEIGHT_SHA256 = "0f63f10540e0e058241891c25b25c4b2aa8f9e008172cc76a0b114fa4b133603"
URL = "https://github.com/KazeDog/scage.git"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", action="store_true", help="Also fetch the 78 MB upstream checkpoint")
    args = parser.parse_args()
    target = ROOT / "external/scage"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", URL, str(target)], check=True)
    elif not (target / ".git").is_dir():
        raise SystemExit("external/scage already exists but is not a git checkout")
    subprocess.run(["git", "-C", str(target), "fetch", "--depth", "1", "origin", COMMIT], check=True)
    subprocess.run(["git", "-C", str(target), "sparse-checkout", "init", "--no-cone"], check=True)
    paths = ["/models/", "/data_process/", "/datasets/", "/utils/", "/config/", "/dump/",
             "/_config.py", "/naive_fg.py", "/LICENSE", "/README.md"]
    if args.weights:
        paths.append("/weights/pretrain/")
    subprocess.run(["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", *paths], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--detach", COMMIT], check=True)
    if args.weights:
        weight = target / "weights/pretrain/pretrain.pth"
        if hashlib.sha256(weight.read_bytes()).hexdigest() != WEIGHT_SHA256:
            raise SystemExit("Upstream pretrained weight checksum mismatch")
    print("Pinned geometry expert is ready.")


if __name__ == "__main__":
    main()
