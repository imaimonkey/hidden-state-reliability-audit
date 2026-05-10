#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--core-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_zeroshot_longpaper.yaml"),
    )
    ap.add_argument(
        "--transfer-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_transfer.yaml"),
    )
    ap.add_argument(
        "--runs-root",
        default=str(ROOT / "provenance_gsm8k" / "outputs" / "runs"),
    )
    ap.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "longpaper_v1"),
    )
    return ap.parse_args()


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(mean(xs)) if xs else None


def _bootstrap_mean_lower(values: list[float | None], *, seed: int, n_resamples: int = 4000) -> float | None:
    xs = np.asarray([float(v) for v in values if v is not None], dtype=np.float64)
    if xs.size == 0:
        return None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_resamples):
        sample = rng.choice(xs, size=xs.size, replace=True)
        draws.append(float(np.mean(sample)))
    return float(np.quantile(draws, 0.025))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, checklist: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Long-Paper Status",
        "",
        f"- overall_status: `{checklist['overall_status']}`",
        f"- complete_runs: `{checklist['complete_runs']}`",
        f"- expected_runs: `{checklist['expected_runs']}`",
        "",
        "## Checks",
        "",
    ]
    for item in checklist.get("checks", []):
        lines.append(f"- {'PASS' if item['pass'] else 'FAIL'} `{item['name']}`: {json.dumps(item.get('details', {}), ensure_ascii=False)}")

    lines.extend(["", "## Core Runs", ""])
    for row in rows:
        lines.append(
            f"- `{row['run_name']}`: auc_gain={row.get('predictive_auc_gain')}, "
            f"acc_gain={row.get('predictive_accuracy_gain')}, "
            f"within_bin={row.get('within_bin_best_delta_acc_mean')}, "
            f"decode_vs_best_scalar={row.get('decode_trigger_vs_best_scalar')}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    from provenance_gsm8k.src.analysis.proof_report import _expected_matrix, _extract_run_row, _scope_rows
    from provenance_gsm8k.src.utils.io import load_yaml, save_json

    args = parse_args()
    core_protocol = load_yaml(args.core_protocol)
    transfer_protocol = load_yaml(args.transfer_protocol)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required_artifacts = list(core_protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", []))
    runs_root = Path(args.runs_root)
    rows = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        if not (run_dir / "config.snapshot.json").exists():
            continue
        rows.append(_extract_run_row(run_dir, required_artifacts))
    scoped = _scope_rows(rows, core_protocol)
    complete_rows = [row for row in scoped if row.get("artifacts_complete")]

    core_req = core_protocol.get("requirements", {}) or {}
    predictive_req = core_req.get("predictive", {}) or {}
    within_req = core_req.get("within_bin", {}) or {}
    decode_req = core_req.get("decode", {}) or {}
    whitebox_req = core_req.get("white_box_control", {}) or {}
    frontier_req = core_req.get("frontier", {}) or {}
    transfer_req = core_req.get("transfer", {}) or {}
    mechanistic_req = core_req.get("mechanistic", {}) or {}

    auc_lower = _bootstrap_mean_lower(
        [row.get("predictive_auc_gain") for row in complete_rows],
        seed=1107,
    )
    predictive_pass_fraction = float(
        np.mean(
            [
                float(row.get("predictive_auc_gain", -1e9)) >= float(predictive_req.get("min_auc_gain", 0.0))
                and float(row.get("predictive_accuracy_gain", -1e9)) >= float(predictive_req.get("min_accuracy_gain", 0.0))
                for row in complete_rows
            ]
        )
    ) if complete_rows else 0.0
    predictive_pass = (
        len(complete_rows) == len(_expected_matrix(core_protocol))
        and (_safe_mean([row.get("predictive_auc_gain") for row in complete_rows]) or 0.0) >= float(predictive_req.get("min_auc_gain", 0.0))
        and (_safe_mean([row.get("predictive_accuracy_gain") for row in complete_rows]) or 0.0) >= float(predictive_req.get("min_accuracy_gain", 0.0))
        and predictive_pass_fraction >= float(predictive_req.get("min_pass_fraction", 0.8))
        and (auc_lower is not None and auc_lower > float(predictive_req.get("bootstrap_auc_gain_lower_bound", 0.0)))
    )

    within_bin_pass = bool(complete_rows) and all(
        float(row.get("within_bin_best_delta_acc_mean", -1e9)) >= float(within_req.get("min_delta_acc_mean", 0.1))
        for row in complete_rows
    )

    decode_wins = [
        row
        for row in complete_rows
        if row.get("decode_trigger_vs_best_scalar") is not None
        and float(row["decode_trigger_vs_best_scalar"]) >= float(decode_req.get("min_gain_over_best_scalar", 0.005))
    ]
    decode_call_ratios = [
        float(row.get("decode_trigger_avg_calls")) / max(1e-8, float(row.get("decode_always_avg_calls")))
        for row in complete_rows
        if row.get("decode_trigger_avg_calls") is not None and row.get("decode_always_avg_calls") is not None
    ]
    decode_pass = (
        len(decode_wins) >= int(decode_req.get("min_cells_beating_best_scalar", 10))
        and (_safe_mean(decode_call_ratios) or 1e9) <= float(decode_req.get("max_avg_calls_ratio_vs_always_sc", 0.70))
    )

    hidden_probe_margin = float(whitebox_req.get("dominance_margin", 0.005))
    hidden_probe_dominance_count = 0
    for row in complete_rows:
        run_dir = Path(str(row["run_dir"]))
        decode_payload = _load_json(run_dir / "decode_ablation.json") or {}
        accuracy = decode_payload.get("accuracy", {}) or {}
        provenance_acc = accuracy.get("trigger_sc_provenance", accuracy.get("trigger_sc"))
        hidden_acc = accuracy.get("trigger_sc_hidden_probe")
        if provenance_acc is None or hidden_acc is None:
            continue
        if float(hidden_acc) - float(provenance_acc) >= hidden_probe_margin:
            hidden_probe_dominance_count += 1
    whitebox_pass = hidden_probe_dominance_count < int(whitebox_req.get("max_hidden_probe_dominance_cells", 9))

    slice_frontier = {}
    for row in complete_rows:
        run_dir = Path(str(row["run_dir"]))
        budget = _load_json(run_dir / "budget_sweep.json") or {}
        has_provenance_frontier = any(
            bool(item.get("is_pareto")) and str(item.get("strategy", "")).startswith("trigger_sc_provenance")
            for item in budget.get("frontier", [])
        )
        slice_key = (str(row.get("model_slug")), str(row.get("dataset_name")))
        slice_frontier[slice_key] = slice_frontier.get(slice_key, False) or has_provenance_frontier
    frontier_pass = sum(1 for value in slice_frontier.values() if value) >= int(frontier_req.get("min_slices_with_provenance_frontier", 3))

    transfer_output_dir = ROOT / transfer_protocol["output_dir"]
    transfer_eval = _load_json(transfer_output_dir / "transfer_eval.json") or {}
    transfer_rows = list(transfer_eval.get("rows", []))
    transfer_pass = any(
        (
            row.get("predictive", {}).get("provenance_auc_gain_over_scalar") is not None
            and float(row["predictive"]["provenance_auc_gain_over_scalar"]) > float(transfer_req.get("min_auc_gain_over_scalar", 0.0))
            and row.get("routing", {}).get("provenance_gain_over_best_scalar") is not None
            and float(row["routing"]["provenance_gain_over_best_scalar"]) > float(transfer_req.get("min_routing_gain_over_best_scalar", 0.0))
        )
        for row in transfer_rows
    )

    mechanistic_rows = []
    for row in complete_rows:
        payload = _load_json(Path(str(row["run_dir"])) / "mechanistic_summary.json") or {}
        mechanistic_rows.append(payload)
    mechanistic_pass = bool(mechanistic_rows) and all(
        int(payload.get("n_exemplars", 0)) >= int(mechanistic_req.get("min_exemplars", 10))
        and bool(payload.get("per_error_type_auc"))
        for payload in mechanistic_rows
    )

    checks = [
        {
            "name": "core_zero_shot_math_gate",
            "pass": predictive_pass and within_bin_pass and decode_pass,
            "details": {
                "mean_auc_gain": _safe_mean([row.get("predictive_auc_gain") for row in complete_rows]),
                "mean_accuracy_gain": _safe_mean([row.get("predictive_accuracy_gain") for row in complete_rows]),
                "predictive_pass_fraction": predictive_pass_fraction,
                "bootstrap_auc_gain_lower": auc_lower,
                "decode_cells_beating_best_scalar": len(decode_wins),
                "mean_decode_call_ratio": _safe_mean(decode_call_ratios),
            },
        },
        {
            "name": "white_box_control",
            "pass": whitebox_pass,
            "details": {
                "hidden_probe_dominance_count": hidden_probe_dominance_count,
                "max_allowed": whitebox_req.get("max_hidden_probe_dominance_cells", 9),
            },
        },
        {
            "name": "frontier_gate",
            "pass": frontier_pass,
            "details": {
                "slice_frontier": {
                    f"{model}|{dataset}": value
                    for (model, dataset), value in sorted(slice_frontier.items())
                },
            },
        },
        {
            "name": "transfer_gate",
            "pass": transfer_pass,
            "details": {
                "n_pairs": len(transfer_rows),
            },
        },
        {
            "name": "mechanistic_gate",
            "pass": mechanistic_pass,
            "details": {
                "min_exemplars": mechanistic_req.get("min_exemplars", 10),
                "n_runs": len(mechanistic_rows),
            },
        },
    ]

    overall_status = (
        "longpaper_ready"
        if all(item["pass"] for item in checks)
        else "core_ready_needs_followup"
        if checks[0]["pass"]
        else "not_ready"
    )

    checklist = {
        "overall_status": overall_status,
        "complete_runs": len(complete_rows),
        "expected_runs": len(_expected_matrix(core_protocol)),
        "checks": checks,
        "summary": {
            "mean_predictive_auc_gain": _safe_mean([row.get("predictive_auc_gain") for row in complete_rows]),
            "mean_predictive_accuracy_gain": _safe_mean([row.get("predictive_accuracy_gain") for row in complete_rows]),
            "mean_within_bin_delta_acc": _safe_mean([row.get("within_bin_best_delta_acc_mean") for row in complete_rows]),
            "mean_decode_trigger_vs_best_scalar": _safe_mean([row.get("decode_trigger_vs_best_scalar") for row in complete_rows]),
            "mean_decode_call_ratio_vs_always_sc": _safe_mean(decode_call_ratios),
            "hidden_probe_dominance_count": hidden_probe_dominance_count,
            "transfer_pairs": len(transfer_rows),
        },
    }

    _write_csv(output_dir / "core_matrix.csv", complete_rows)
    save_json(output_dir / "longpaper_claim_checklist.json", checklist)
    _write_markdown(output_dir / "longpaper_status.md", checklist, complete_rows)
    print(f"[longpaper] status={overall_status}")
    print(f"[longpaper] checklist={output_dir / 'longpaper_claim_checklist.json'}")
    print(f"[longpaper] status_md={output_dir / 'longpaper_status.md'}")


if __name__ == "__main__":
    main()
