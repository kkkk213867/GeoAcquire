from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from geoacquire.tdc_io import load_single_task, split_summary
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/tdc6_audit.yaml")
    return p.parse_args()


def main() -> None:
    cfg = load_yaml(parse_args().config)
    seed = int(cfg.get("seed", 2027))
    set_seed(seed)
    cache = cfg.get("tdc_cache", "data/cache/tdc")
    ensure_dirs(cache, "data/processed", "reports/tables", "artifacts")
    summaries = []
    failures = []
    for task in cfg.get("tasks", []):
        name = task["name"] if isinstance(task, dict) else str(task)
        try:
            split = load_single_task(name, cache=cache, seed=seed)
            summaries.append(split_summary(name, split))
            out_dir = Path("data/processed") / name
            ensure_dirs(out_dir)
            for key, df in split.items():
                df.to_parquet(out_dir / f"{key}.parquet", index=False)
        except Exception as exc:
            failures.append({"task": name, "error": f"{type(exc).__name__}:{exc}"})
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("reports/tables/table_fetch_datasets.csv", index=False)
    Path("reports/tables/table_fetch_datasets.md").write_text(
        summary_df.to_markdown(index=False), encoding="utf-8"
    )
    leak_cols = [c for c in summary_df.columns if c.endswith("_parent_overlap")]
    if leak_cols:
        leak_df = summary_df[["task", *leak_cols]].copy()
        leak_df["total_parent_overlap"] = leak_df[leak_cols].sum(axis=1)
        leak_df["leakage_status"] = leak_df["total_parent_overlap"].map(
            lambda x: "needs_corrected_split" if x > 0 else "pass"
        )
    else:
        leak_df = pd.DataFrame(columns=["task", "total_parent_overlap", "leakage_status"])
    leak_df.to_csv("reports/tables/table_step2_leakage_audit.csv", index=False)
    Path("reports/tables/table_step2_leakage_audit.md").write_text(
        leak_df.to_markdown(index=False), encoding="utf-8"
    )
    flagged = leak_df[leak_df["leakage_status"] != "pass"].to_dict("records")
    Path("reports/run_leakage_audit.md").write_text(
        "\n".join(
            [
                "# Step 2 Leakage Audit",
                "",
                "Official PyTDC scaffold splits were reconstructed for the six development tasks.",
                "Parent InChIKey overlap is treated as a protocol risk. Official tables can be kept",
                "with explicit flags, but internal proper/validation/calibration/test splits must be",
                "corrected before any training or routing claim uses these tasks.",
                "",
                "## Summary",
                "",
                leak_df.to_markdown(index=False),
                "",
                "## Action",
                "",
                "- Tasks marked `pass`: continue to internal split construction.",
                "- Tasks marked `needs_corrected_split`: generate corrected molecule-level splits before Step 4 training.",
                "- Do not tune any model on official test results.",
            ]
        ),
        encoding="utf-8",
    )
    write_json("artifacts/run_tdc_failures.json", failures)
    write_json(
        "artifacts/run_leakage_status.json",
        {
            "n_tasks": int(len(summary_df)),
            "n_flagged": int(len(flagged)),
            "flagged": flagged,
        },
    )
    print(summary_df.to_markdown(index=False))
    print(leak_df.to_markdown(index=False))
    if failures:
        print("FAILURES", failures)


if __name__ == "__main__":
    main()
