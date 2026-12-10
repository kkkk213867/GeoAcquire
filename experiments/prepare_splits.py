from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from geoacquire.tdc_io import load_task, split_summary, task_label
from geoacquire.utils import ensure_dirs, load_yaml, set_seed, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/dev6.yaml")
    return p.parse_args()


def main() -> None:
    cfg = load_yaml(parse_args().config)
    seed = int(cfg.get("seed", 2027))
    set_seed(seed)
    ensure_dirs("data/processed/dev6", "reports/tables", "artifacts")
    summaries = []
    failures = []
    for task in cfg.get("tasks", []):
        label = task_label(task)
        try:
            split = load_task(
                task,
                cache=cfg.get("tdc_cache", "data/cache/tdc"),
                external_cache=cfg.get("external_cache", "data/cache/external"),
                seed=seed,
            )
            summaries.append(split_summary(label, split))
            out_dir = Path("data/processed/dev6") / label
            ensure_dirs(out_dir)
            for key, df in split.items():
                df.to_parquet(out_dir / f"{key}.parquet", index=False)
        except Exception as exc:
            failures.append({"task": label, "error": f"{type(exc).__name__}:{exc}"})
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv("reports/tables/table_step2b_dev6_split_snapshot.csv", index=False)
    Path("reports/tables/table_step2b_dev6_split_snapshot.md").write_text(
        summary_df.to_markdown(index=False), encoding="utf-8"
    )
    leak_cols = [c for c in summary_df.columns if c.endswith("_parent_overlap")]
    if leak_cols:
        leak_df = summary_df[["task", *leak_cols]].copy()
        leak_df["total_parent_overlap"] = leak_df[leak_cols].sum(axis=1)
        leak_df["leakage_status"] = leak_df["total_parent_overlap"].map(
            lambda x: "fail" if x > 0 else "pass"
        )
    else:
        leak_df = pd.DataFrame(columns=["task", "total_parent_overlap", "leakage_status"])
    leak_df.to_csv("reports/tables/table_step2b_dev6_leakage_audit.csv", index=False)
    Path("reports/tables/table_step2b_dev6_leakage_audit.md").write_text(
        leak_df.to_markdown(index=False), encoding="utf-8"
    )
    write_json("artifacts/run_dev6_failures.json", failures)
    write_json(
        "artifacts/run_dev6_status.json",
        {
            "n_tasks": int(len(summary_df)),
            "n_failures": int(len(failures)),
            "n_leak_fail": int((leak_df.get("leakage_status") == "fail").sum())
            if len(leak_df)
            else 0,
            "failures": failures,
        },
    )
    print(summary_df.to_markdown(index=False))
    print(leak_df.to_markdown(index=False))
    if failures:
        print("FAILURES", failures)


if __name__ == "__main__":
    main()
