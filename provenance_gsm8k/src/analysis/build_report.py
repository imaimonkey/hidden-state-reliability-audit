from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from provenance_gsm8k.src.utils.io import load_pickle, save_json


def _scalar_distribution(raw_payload: dict[str, Any]) -> dict[str, Any]:
    out = {}
    records = raw_payload.get("records", [])
    if not records:
        return out
    keys = sorted(records[0].get("scalars", {}).keys())
    for k in keys:
        vals = [r.get("scalars", {}).get(k) for r in records]
        arr = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        out[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "q10": float(np.quantile(arr, 0.10)),
            "q50": float(np.quantile(arr, 0.50)),
            "q90": float(np.quantile(arr, 0.90)),
        }
    return out


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_report(run_dir: Path) -> dict[str, Any]:
    raw_payload = load_pickle(run_dir / "raw.pkl")
    collect_summary = _load_json_if_exists(run_dir / "collect_summary.json") or {}
    within_bin = _load_json_if_exists(run_dir / "within_bin.json")
    predictive = _load_json_if_exists(run_dir / "predictive_models.json")
    decode = _load_json_if_exists(run_dir / "decode_ablation.json")

    table1 = {
        "baseline_accuracy": {
            "greedy_or_base": float(collect_summary.get("accuracy", 0.0)),
            "temp_sampling_single": float(decode["accuracy"].get("sample_single", 0.0)) if decode else None,
        },
        "scalar_distribution": _scalar_distribution(raw_payload),
    }

    table2 = {
        "within_bin_results": within_bin.get("scalar_results", {}) if within_bin else {},
        "delta_acc_summary": {
            k: v.get("summary", {})
            for k, v in (within_bin.get("scalar_results", {}) if within_bin else {}).items()
        },
        "top_examples": {
            k: v.get("top_examples", [])
            for k, v in (within_bin.get("scalar_results", {}) if within_bin else {}).items()
        },
    }

    report = {
        "table_1_baseline_and_scalar_distribution": table1,
        "table_2_within_bin_clustering": table2,
        "table_3_predictive_model_comparison": predictive or {},
        "table_4_provenance_decoding_ablation": decode or {},
        "figures": {
            "figure1_same_scalar_pi_scatter": str(run_dir / "plots" / "figure1_same_scalar_pi_scatter.png"),
            "figure2_delta_acc_hist": str(run_dir / "plots" / "figure2_delta_acc_hist.png"),
            "figure3_calibration_curve": str(run_dir / "plots" / "figure3_calibration_curve.png"),
        },
    }
    save_json(run_dir / "analysis.json", report)
    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    report = build_report(run_dir)
    print(f"[report] saved {run_dir / 'analysis.json'}")
    print(f"[report] table3 keys: {list(report.get('table_3_predictive_model_comparison', {}).keys())}")


if __name__ == "__main__":
    main()
