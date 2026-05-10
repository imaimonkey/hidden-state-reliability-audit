#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_transfer.yaml"),
    )
    ap.add_argument(
        "--runs-root",
        default=str(ROOT / "provenance_gsm8k" / "outputs" / "runs"),
    )
    return ap.parse_args()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    from provenance_gsm8k.src.analysis.proof_report import _extract_run_row, _scope_rows
    from provenance_gsm8k.src.analysis.transfer_eval import evaluate_transfer_pair, load_transfer_bundle, save_transfer_eval
    from provenance_gsm8k.src.utils.io import load_yaml

    args = parse_args()
    protocol = load_yaml(args.protocol)
    core_protocol = load_yaml(protocol["core_protocol"])
    output_dir = (ROOT / protocol["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    primary_quantile = float(protocol.get("threshold_quantile", 0.65))
    seed = int(protocol.get("seed", 42))

    required_artifacts = list(core_protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", []))
    required_artifacts.extend(["decode_trace.jsonl", "router_models_summary.json", "mechanistic_summary.json"])

    runs_root = Path(args.runs_root)
    rows = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        if not (run_dir / "config.snapshot.json").exists():
            continue
        rows.append(_extract_run_row(run_dir, required_artifacts))

    scoped = _scope_rows(rows, core_protocol)
    scoped = [row for row in scoped if row.get("seed") == seed and row.get("regime") == "zeroshot" and row.get("artifacts_complete")]
    by_key = {
        (str(row.get("model_slug")), str(row.get("dataset_name"))): row
        for row in scoped
    }

    models = sorted({str(row.get("model_slug")) for row in scoped})
    datasets = sorted({str(row.get("dataset_name")) for row in scoped})
    transfer_rows = []

    for model_slug in models:
        if len(datasets) >= 2:
            source = by_key.get((model_slug, datasets[0]))
            target = by_key.get((model_slug, datasets[1]))
            if source and target:
                transfer_rows.append(("dataset_transfer", source, target))
                transfer_rows.append(("dataset_transfer", target, source))
    for dataset_name in datasets:
        if len(models) >= 2:
            source = by_key.get((models[0], dataset_name))
            target = by_key.get((models[1], dataset_name))
            if source and target:
                transfer_rows.append(("model_transfer", source, target))
                transfer_rows.append(("model_transfer", target, source))

    pair_results = []
    csv_rows = []
    for axis, source_row, target_row in transfer_rows:
        source_run = Path(source_row["run_dir"])
        target_run = Path(target_row["run_dir"])
        result = evaluate_transfer_pair(
            load_transfer_bundle(source_run),
            load_transfer_bundle(target_run),
            primary_quantile=primary_quantile,
        )
        result["axis"] = axis
        pair_results.append(result)
        csv_rows.append(
            {
                "axis": axis,
                "source_run": source_row["run_name"],
                "target_run": target_row["run_name"],
                "source_model": source_row["model_slug"],
                "target_model": target_row["model_slug"],
                "source_dataset": source_row["dataset_name"],
                "target_dataset": target_row["dataset_name"],
                "provenance_auc_gain_over_scalar": result["predictive"]["provenance_auc_gain_over_scalar"],
                "provenance_routing_gain_over_best_scalar": result["routing"]["provenance_gain_over_best_scalar"],
                "best_scalar_name": result["routing"]["best_scalar_name"],
            }
        )

    save_transfer_eval(output_dir / "transfer_eval.json", pair_results)
    _write_csv(output_dir / "transfer_matrix.csv", csv_rows)
    print(f"[transfer] pairs={len(pair_results)}")
    print(f"[transfer] eval={output_dir / 'transfer_eval.json'}")
    print(f"[transfer] matrix={output_dir / 'transfer_matrix.csv'}")


if __name__ == "__main__":
    main()
