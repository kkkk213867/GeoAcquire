from __future__ import annotations

import json
import sys

from geoacquire.geometry_features import generate_geometry_features


def main() -> None:
    payload = json.loads(sys.stdin.read())
    conf_cfg = dict(payload.get("conf_cfg", {}))
    conf_cfg.pop("per_molecule_timeout_s", None)
    row = generate_geometry_features(
        payload["smiles"],
        seed=int(payload["seed"]),
        **conf_cfg,
    )
    print(json.dumps(row, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
