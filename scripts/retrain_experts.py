"""Run the data-to-expert-to-router pipeline using portable, explicit run names."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["tdc22", "confirmation", "dev6"], default="tdc22")
    parser.add_argument("--phases", nargs="+", choices=["train", "oof", "predict", "benchmark"], default=["train", "oof", "predict", "benchmark"])
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--seeds", nargs="+", type=int, default=[2027, 2039, 2053, 2063, 2081])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    settings = json.loads((ROOT / "configs/expert_settings.json").read_text())
    expert = settings[args.suite]
    workers = min(max(1, (os.cpu_count() or 1) - 30), max(1, args.workers))
    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "TORCH_NUM_THREADS": "1"})
    env["SCAGE_MMFF_NUM_CONFS"] = str(expert["mmff_num_confs"])
    env["SCAGE_MMFF_MAX_ITERS"] = str(expert["mmff_max_iters"])
    config = f"configs/{args.suite}.yaml"
    prefix = args.suite
    seeds = ["--seeds", *map(str, args.seeds)]
    tasks = ["--tasks", *args.tasks] if args.tasks else []
    weight = "external/scage/weights/pretrain/pretrain.pth"
    if args.suite == "confirmation":
        from scripts.unpack_inputs import restore
        restore({"molecular_exclusions"})

    def run(module: str, arguments: list[str]) -> None:
        subprocess.run([sys.executable, "-m", "experiments." + module, *arguments], cwd=ROOT, env=env, check=True)

    if "train" in args.phases:
        expert_flags = [arg for key, value in expert.items() for arg in ("--" + key.replace("_", "-"), str(value))]
        run("train_geometry_expert", ["--mode", "all", "--config", config, "--run-name", prefix + "_geometry",
                                     "--pretrained-path", weight, "--gpu", str(args.gpu), "--max-workers", str(workers),
                                     "--torch-num-threads", "1", *expert_flags, *seeds, *tasks])
    if "oof" in args.phases:
        run("build_oof_geometry", ["--config", config, "--run-name", prefix + "_oof", "--source-run-name", prefix + "_geometry",
                                   "--pretrained-path", weight, "--gpus", str(args.gpu), "--max-parallel", "1",
                                   "--max-workers", str(workers), "--torch-num-threads", "1", "--lgbm-n-jobs", "1",
                                   "--epochs", str(settings["oof"]["epochs"]), "--patience", str(settings["oof"]["patience"]),
                                   "--folds", str(settings["oof"]["folds"]), *seeds, *tasks])
    if "predict" in args.phases:
        run("fit_value_router", ["--config", config, "--run-name", prefix + "_predictions", "--value-run-name", prefix + "_oof",
                                 "--scage-run-name", prefix + "_geometry", "--gpus", str(args.gpu), "--torch-num-threads", "1",
                                 "--lgbm-n-jobs", "1", *seeds, *tasks])
    if "benchmark" in args.phases:
        run("deferral_benchmark", ["--config", config, "--run-name", prefix + "_comparison", "--policy-run-name", prefix + "_predictions",
                                   "--value-run-name", prefix + "_oof", "--max-workers", str(workers), "--lgbm-n-jobs", "1", *seeds, *tasks])


if __name__ == "__main__":
    main()
