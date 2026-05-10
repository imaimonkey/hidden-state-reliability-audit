#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from provenance_gsm8k.src.analysis.proof_report import _expected_matrix, _extract_run_row, _scope_rows
from provenance_gsm8k.src.utils.io import load_yaml, save_json


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(mean(xs)) if xs else None


def _ratio(num: int, den: int) -> float:
    return float(num / den) if den else 0.0


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _dataset_label(row: dict[str, Any]) -> str:
    return str(row.get("dataset_name") or row.get("dataset_id") or "unknown")


def _model_label(row: dict[str, Any]) -> str:
    return str(row.get("model_slug") or row.get("model_path") or "unknown")


def _claim_flags(row: dict[str, Any], analysis: dict[str, Any], targets: dict[str, Any]) -> dict[str, Any]:
    always_calls = row.get("decode_always_avg_calls")
    trigger_calls = row.get("decode_trigger_avg_calls")
    calls_ratio = None
    if always_calls is not None and trigger_calls is not None and float(always_calls) > 0.0:
        calls_ratio = float(trigger_calls) / float(always_calls)

    aucs = (
        analysis.get("table_5_mechanistic_disagreement", {})
        .get("router_family_auc_wrong_answer", {})
    )
    provenance_auc = aucs.get("provenance")
    hidden_probe_auc = aucs.get("hidden_probe")
    best_scalar_auc = aucs.get("best_scalar")

    predictive_pass = (
        row.get("predictive_auc_gain") is not None
        and row.get("predictive_accuracy_gain") is not None
        and float(row["predictive_auc_gain"]) >= float(targets.get("min_predictive_auc_gain", 0.0))
        and float(row["predictive_accuracy_gain"]) >= float(targets.get("min_predictive_accuracy_gain", 0.0))
    )
    within_pass = (
        row.get("within_bin_best_delta_acc_mean") is not None
        and float(row["within_bin_best_delta_acc_mean"]) >= float(targets.get("min_within_bin_delta_acc_mean", 0.0))
    )
    decode_baseline_pass = (
        row.get("decode_trigger_gain_over_baseline") is not None
        and calls_ratio is not None
        and float(row["decode_trigger_gain_over_baseline"]) >= float(targets.get("min_decode_gain_over_baseline", 0.0))
        and float(calls_ratio) <= float(targets.get("max_avg_calls_ratio_vs_always_sc", 1.0))
    )
    decode_scalar_pass = (
        row.get("decode_trigger_vs_best_scalar") is not None
        and float(row["decode_trigger_vs_best_scalar"]) >= float(targets.get("min_decode_gain_over_best_scalar", 0.0))
    )

    return {
        "calls_ratio_vs_always": calls_ratio,
        "predictive_pass": predictive_pass,
        "within_pass": within_pass,
        "decode_baseline_pass": decode_baseline_pass,
        "decode_scalar_pass": decode_scalar_pass,
        "provenance_auc_wrong_answer": provenance_auc,
        "hidden_probe_auc_wrong_answer": hidden_probe_auc,
        "best_scalar_auc_wrong_answer": best_scalar_auc,
        "hidden_probe_beats_provenance": (
            hidden_probe_auc is not None
            and provenance_auc is not None
            and float(hidden_probe_auc) > float(provenance_auc)
        ),
        "provenance_beats_best_scalar_auc": (
            provenance_auc is not None
            and best_scalar_auc is not None
            and float(provenance_auc) > float(best_scalar_auc)
        ),
    }


def _group_summary(rows: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(key) or "unknown")].append(row)
    out = []
    for group_key in sorted(groups):
        items = groups[group_key]
        out.append(
            {
                key: group_key,
                "n_runs": len(items),
                "predictive_pass_fraction": _ratio(sum(1 for item in items if item["predictive_pass"]), len(items)),
                "within_pass_fraction": _ratio(sum(1 for item in items if item["within_pass"]), len(items)),
                "decode_baseline_pass_fraction": _ratio(sum(1 for item in items if item["decode_baseline_pass"]), len(items)),
                "decode_scalar_pass_fraction": _ratio(sum(1 for item in items if item["decode_scalar_pass"]), len(items)),
                "hidden_probe_beats_provenance_fraction": _ratio(
                    sum(1 for item in items if item["hidden_probe_beats_provenance"]), len(items)
                ),
                "mean_predictive_auc_gain": _safe_mean([item.get("predictive_auc_gain") for item in items]),
                "mean_predictive_accuracy_gain": _safe_mean([item.get("predictive_accuracy_gain") for item in items]),
                "mean_decode_gain_over_best_scalar": _safe_mean([item.get("decode_trigger_vs_best_scalar") for item in items]),
            }
        )
    return out


def build_reliability_audit_report(
    runs_root: Path,
    output_dir: Path,
    core_protocol_path: Path,
    transfer_protocol_path: Path,
) -> dict[str, Any]:
    core_protocol = load_yaml(core_protocol_path)
    transfer_protocol = load_yaml(transfer_protocol_path)
    required_artifacts = list(
        core_protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", [])
    )
    targets = dict(core_protocol.get("audit_targets", {}) or {})

    rows = []
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if not (run_dir / "config.snapshot.json").exists():
            continue
        rows.append(_extract_run_row(run_dir, required_artifacts))

    scoped_rows = _scope_rows(rows, core_protocol)
    expected = _expected_matrix(core_protocol)
    complete_rows = [row for row in scoped_rows if row.get("artifacts_complete")]

    enriched_rows = []
    for row in complete_rows:
        run_dir = Path(str(row["run_dir"]))
        analysis = _load_json(run_dir / "analysis.json") or {}
        flags = _claim_flags(row, analysis, targets)
        enriched_rows.append(
            {
                **row,
                **flags,
                "dataset_label": _dataset_label(row),
                "model_label": _model_label(row),
                "predictive_without_policy": bool(flags["predictive_pass"] and not flags["decode_scalar_pass"]),
                "operational_without_signal": bool(flags["decode_scalar_pass"] and not flags["predictive_pass"]),
            }
        )

    transfer_output_dir = ROOT / str(transfer_protocol.get("output_dir", "results/reliability_audit/transfer"))
    transfer_eval = _load_json(transfer_output_dir / "transfer_eval.json") or {}
    transfer_rows = list(transfer_eval.get("rows", [])) if isinstance(transfer_eval, dict) else []
    transfer_summary_rows = []
    transfer_auc_min = float(targets.get("transfer_min_predictive_auc_gain_over_scalar", 0.0))
    transfer_route_min = float(targets.get("transfer_min_routing_gain_over_best_scalar", 0.0))
    for row in transfer_rows:
        predictive = row.get("predictive", {}) or {}
        routing = row.get("routing", {}) or {}
        transfer_summary_rows.append(
            {
                "axis": row.get("axis"),
                "source_run": Path(str(row.get("source_run", ""))).name,
                "target_run": Path(str(row.get("target_run", ""))).name,
                "provenance_auc_gain_over_scalar": predictive.get("provenance_auc_gain_over_scalar"),
                "provenance_routing_gain_over_best_scalar": routing.get("provenance_gain_over_best_scalar"),
                "predictive_positive": (
                    predictive.get("provenance_auc_gain_over_scalar") is not None
                    and float(predictive["provenance_auc_gain_over_scalar"]) > transfer_auc_min
                ),
                "routing_positive": (
                    routing.get("provenance_gain_over_best_scalar") is not None
                    and float(routing["provenance_gain_over_best_scalar"]) > transfer_route_min
                ),
            }
        )

    dataset_summary = _group_summary(enriched_rows, "dataset_label")
    model_summary = _group_summary(enriched_rows, "model_label")

    predictive_pass_count = sum(1 for row in enriched_rows if row["predictive_pass"])
    within_pass_count = sum(1 for row in enriched_rows if row["within_pass"])
    decode_baseline_pass_count = sum(1 for row in enriched_rows if row["decode_baseline_pass"])
    decode_scalar_pass_count = sum(1 for row in enriched_rows if row["decode_scalar_pass"])
    hidden_probe_beats_count = sum(1 for row in enriched_rows if row["hidden_probe_beats_provenance"])
    predictive_not_policy_count = sum(1 for row in enriched_rows if row["predictive_without_policy"])

    transfer_predictive_positive = sum(1 for row in transfer_summary_rows if row["predictive_positive"])
    transfer_routing_positive = sum(1 for row in transfer_summary_rows if row["routing_positive"])

    total_expected = len(expected)
    total_complete = len(complete_rows)
    total_core = len(enriched_rows)
    assessment = "insufficient_data"
    if total_core:
        decode_scalar_fraction = _ratio(decode_scalar_pass_count, total_core)
        transfer_routing_fraction = _ratio(transfer_routing_positive, len(transfer_summary_rows))
        if decode_scalar_fraction < 0.5 or (transfer_summary_rows and transfer_routing_fraction < 0.5):
            assessment = "fragile_operational_claim"
        elif _ratio(predictive_pass_count, total_core) > decode_scalar_fraction:
            assessment = "signal_survives_policy_does_not"
        else:
            assessment = "mixed_evidence"

    summary = {
        "overall_assessment": assessment,
        "recommended_paper_position": "evaluation_and_critique",
        "expected_core_runs": total_expected,
        "complete_core_runs": total_complete,
        "core_completeness_fraction": _ratio(total_complete, total_expected),
        "predictive_pass_fraction": _ratio(predictive_pass_count, total_core),
        "within_pass_fraction": _ratio(within_pass_count, total_core),
        "decode_baseline_pass_fraction": _ratio(decode_baseline_pass_count, total_core),
        "decode_scalar_pass_fraction": _ratio(decode_scalar_pass_count, total_core),
        "hidden_probe_beats_provenance_fraction": _ratio(hidden_probe_beats_count, total_core),
        "predictive_without_policy_fraction": _ratio(predictive_not_policy_count, total_core),
        "mean_predictive_auc_gain": _safe_mean([row.get("predictive_auc_gain") for row in enriched_rows]),
        "mean_predictive_accuracy_gain": _safe_mean([row.get("predictive_accuracy_gain") for row in enriched_rows]),
        "mean_decode_gain_over_best_scalar": _safe_mean([row.get("decode_trigger_vs_best_scalar") for row in enriched_rows]),
        "mean_calls_ratio_vs_always": _safe_mean([row.get("calls_ratio_vs_always") for row in enriched_rows]),
        "transfer_pairs": len(transfer_summary_rows),
        "transfer_predictive_positive_fraction": _ratio(transfer_predictive_positive, len(transfer_summary_rows)),
        "transfer_routing_positive_fraction": _ratio(transfer_routing_positive, len(transfer_summary_rows)),
        "key_findings": [
            f"within-bin separation passes on {within_pass_count}/{total_core} complete core runs",
            f"predictive uplift passes on {predictive_pass_count}/{total_core} complete core runs",
            f"matched-budget routing over best scalar passes on {decode_scalar_pass_count}/{total_core} complete core runs",
            f"hidden probe beats provenance on {hidden_probe_beats_count}/{total_core} complete core runs",
            f"frozen transfer shows positive predictive gain on {transfer_predictive_positive}/{len(transfer_summary_rows)} pairs",
            f"frozen transfer shows positive routing gain on {transfer_routing_positive}/{len(transfer_summary_rows)} pairs",
        ],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "core_rows.csv", enriched_rows)
    _write_csv(output_dir / "dataset_summary.csv", dataset_summary)
    _write_csv(output_dir / "model_summary.csv", model_summary)
    _write_csv(output_dir / "transfer_rows.csv", transfer_summary_rows)
    save_json(output_dir / "reliability_audit_report.json", summary)

    lines = [
        "# Reliability Audit Report",
        "",
        f"- overall_assessment: `{summary['overall_assessment']}`",
        f"- recommended_paper_position: `{summary['recommended_paper_position']}`",
        f"- expected_core_runs: `{summary['expected_core_runs']}`",
        f"- complete_core_runs: `{summary['complete_core_runs']}`",
        f"- core_completeness_fraction: `{summary['core_completeness_fraction']}`",
        f"- predictive_pass_fraction: `{summary['predictive_pass_fraction']}`",
        f"- within_pass_fraction: `{summary['within_pass_fraction']}`",
        f"- decode_baseline_pass_fraction: `{summary['decode_baseline_pass_fraction']}`",
        f"- decode_scalar_pass_fraction: `{summary['decode_scalar_pass_fraction']}`",
        f"- hidden_probe_beats_provenance_fraction: `{summary['hidden_probe_beats_provenance_fraction']}`",
        f"- predictive_without_policy_fraction: `{summary['predictive_without_policy_fraction']}`",
        f"- transfer_pairs: `{summary['transfer_pairs']}`",
        f"- transfer_predictive_positive_fraction: `{summary['transfer_predictive_positive_fraction']}`",
        f"- transfer_routing_positive_fraction: `{summary['transfer_routing_positive_fraction']}`",
        "",
        "## Key Findings",
        "",
    ]
    for finding in summary["key_findings"]:
        lines.append(f"- {finding}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            f"- core_rows_csv: `{output_dir / 'core_rows.csv'}`",
            f"- dataset_summary_csv: `{output_dir / 'dataset_summary.csv'}`",
            f"- model_summary_csv: `{output_dir / 'model_summary.csv'}`",
            f"- transfer_rows_csv: `{output_dir / 'transfer_rows.csv'}`",
            f"- report_json: `{output_dir / 'reliability_audit_report.json'}`",
        ]
    )
    (output_dir / "reliability_audit_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(ROOT / "provenance_gsm8k" / "outputs" / "runs"))
    ap.add_argument("--output-dir", default=str(ROOT / "results" / "reliability_audit" / "report"))
    ap.add_argument(
        "--core-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_reliability_audit_core.yaml"),
    )
    ap.add_argument(
        "--transfer-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_reliability_audit_transfer.yaml"),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_reliability_audit_report(
        runs_root=Path(args.runs_root),
        output_dir=Path(args.output_dir),
        core_protocol_path=Path(args.core_protocol),
        transfer_protocol_path=Path(args.transfer_protocol),
    )
    print(f"[audit] assessment={summary['overall_assessment']}")
    print(f"[audit] report={Path(args.output_dir) / 'reliability_audit_report.md'}")


if __name__ == "__main__":
    main()
