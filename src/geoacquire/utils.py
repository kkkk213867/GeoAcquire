from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def ensure_dirs(*paths: str | Path) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def run_capture(cmd: list[str], timeout: int = 30) -> dict[str, Any]:
    try:
        p = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout, check=False)
        return {"cmd": cmd, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:  # pragma: no cover - environment diagnostic path
        return {"cmd": cmd, "error": repr(exc)}


def package_versions(modules: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in modules:
        try:
            mod = __import__(name)
            out[name] = str(getattr(mod, "__version__", "OK"))
        except Exception as exc:
            out[name] = f"MISSING:{type(exc).__name__}:{exc}"
    return out


def environment_manifest() -> dict[str, Any]:
    return {"python_version": sys.version.split()[0], "package_versions": package_versions(["numpy", "pandas", "scipy", "sklearn", "lightgbm", "rdkit", "torch"])}


def write_json(path: str | Path, obj: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)


def available_workers(max_workers: int | None = None, reserve_cpu: int = 30) -> int:
    total = os.cpu_count() or 1
    allowed = max(1, total - reserve_cpu)
    return min(allowed, max_workers) if max_workers else allowed
