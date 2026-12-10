"""Recompute reference summaries from full-precision per-run records; no GPU needed."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/reference"
OUT = ROOT / "results/reproduced"


def read(name: str) -> list[dict[str, str]]:
    with gzip.open(SOURCE / (name + ".csv.gz"), "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["method"], float(row["epsilon"]))].append(row)
    result = []
    for (method, eps), group in sorted(groups.items()):
        per_seed = defaultdict(list)
        for row in group:
            per_seed[int(row["seed"])].append(row)
        saving = [statistics.mean(float(r["cost_saving"]) for r in rs) for rs in per_seed.values()]
        loss = [statistics.mean(float(r["test_excess_loss"]) for r in rs) for rs in per_seed.values()]
        regrets = {}
        for kind in ("classification", "regression"):
            values = [float(r["primary_metric_regret"]) for r in group if r["task_type"] == kind]
            regrets[kind] = statistics.mean(values) if values else None
        result.append({"method": method, "epsilon": eps,
                       "saving_mean_percent": 100 * statistics.mean(saving),
                       "saving_sd_percent": 100 * statistics.stdev(saving),
                       "excess_mean": statistics.mean(loss), "excess_sd": statistics.stdev(loss),
                       "observed_violations": sum(r["violation"].lower() in {"true", "1"} for r in group),
                       "evaluations": len(group), "auroc_regret": regrets["classification"],
                       "spearman_regret": regrets["regression"]})
    return result


def main() -> None:
    for item in json.loads((SOURCE / "index.json").read_text()):
        content = (ROOT / item["file"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != item["sha256"]:
            raise ValueError(item["file"])
    records = read("deferral_benchmark")
    assert len(records) == 880
    assert len({r["task"] for r in records}) == 22
    assert {int(r["seed"]) for r in records} == {2027, 2039, 2053, 2063, 2081}
    assert len({(r["task"], r["seed"], r["epsilon"], r["method"]) for r in records}) == 880
    main_rows = summarize(records)
    geo = next(r for r in main_rows if r["method"] == "GeoAcquire_OOFValue_Betting_LTT" and r["epsilon"] == .1)
    assert math.isclose(geo["saving_mean_percent"], 76.96498335228867, abs_tol=1e-10)
    write("main_comparison.csv", main_rows)
    confirmation = read("confirmation_benchmark")
    assert len(confirmation) == 80
    write("independent_confirmation.csv", summarize(confirmation))
    ablations = read("acquisition_baselines")
    write("component_comparison.csv", summarize(ablations))
    timing = read("runtime_betting")
    always = [float(r["always_scage_total_s"]) for r in timing]
    selective = [float(r["geoacquire_total_s"]) for r in timing]
    for r in timing:
        assert math.isclose(float(r["always_scage_total_s"]), float(r["all_conformer_s"]) + float(r["all_scage_inference_s"]), abs_tol=1e-8)
        assert math.isclose(float(r["geoacquire_total_s"]), sum(float(r[x]) for x in ("f0_feature_predict_s", "router_s", "selected_conformer_s", "selected_scage_inference_s")), abs_tol=1e-8)
    time_saving = 100 * (1 - statistics.mean(selective) / statistics.mean(always))
    assert round(time_saving, 2) == 44.69
    write("runtime.csv", [{"always_mean_s": statistics.mean(always), "selective_mean_s": statistics.mean(selective),
                            "ratio_of_means_saving_percent": time_saving,
                            "mean_per_repeat_saving_percent": statistics.mean(100 * (1 - s / a) for s, a in zip(selective, always)),
                            "repeats": len(timing)}])
    print(json.dumps({"status": "PASS", "main_evaluations": len(records), "confirmation_evaluations": len(confirmation),
                      "saving_percent": geo["saving_mean_percent"], "time_saving_percent": time_saving}, indent=2))


if __name__ == "__main__":
    main()
