from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from provenance_gsm8k.src.analysis.proof_report import build_proof_report
from provenance_gsm8k.src.utils.io import load_yaml, save_json


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _safe_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(mean(xs)) if xs else None


def _safe_min(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(min(xs)) if xs else None


def _safe_max(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(max(xs)) if xs else None


def _to_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    return float(value)


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _assess_run(row: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    req = protocol.get("requirements", {})
    predictive_req = req.get("predictive", {})
    within_req = req.get("within_bin", {})
    decode_req = req.get("decode", {})

    auc_gain = _to_float(row.get("predictive_auc_gain"))
    accuracy_gain = _to_float(row.get("predictive_accuracy_gain"))
    auc_gain_lower = _to_float(row.get("predictive_auc_gain_lower95"))
    accuracy_gain_lower = _to_float(row.get("predictive_accuracy_gain_lower95"))
    within_bin = _to_float(row.get("within_bin_best_delta_acc_mean"))
    trigger_gain = _to_float(row.get("decode_trigger_gain_over_baseline"))
    trigger_vs_scalar = _to_float(row.get("decode_trigger_vs_best_scalar"))
    trigger_calls = _to_float(row.get("decode_trigger_avg_calls"))
    always_calls = _to_float(row.get("decode_always_avg_calls"))
    calls_ratio = None
    if trigger_calls is not None and always_calls not in (None, 0.0):
        calls_ratio = float(trigger_calls) / float(always_calls)

    min_auc = float(predictive_req.get("min_auc_gain", 0.0))
    min_accuracy = float(predictive_req.get("min_accuracy_gain", 0.0))
    min_auc_lower = predictive_req.get("min_auc_gain_lower_bound")
    min_accuracy_lower = predictive_req.get("min_accuracy_gain_lower_bound")
    min_within_bin = float(within_req.get("min_delta_acc_mean", 0.0))
    min_trigger_gain = float(decode_req.get("min_gain_over_baseline", 0.0))
    min_trigger_vs_scalar = float(decode_req.get("min_gain_over_best_scalar", 0.0))
    max_calls_ratio = float(decode_req.get("max_avg_calls_ratio_vs_always_sc", 1.0))
    max_negative_auc = predictive_req.get("max_negative_auc_gain")
    max_negative_accuracy = predictive_req.get("max_negative_accuracy_gain")

    predictive_threshold_pass = (
        auc_gain is not None
        and accuracy_gain is not None
        and auc_gain >= min_auc
        and accuracy_gain >= min_accuracy
    )
    if min_auc_lower is not None:
        predictive_threshold_pass = (
            predictive_threshold_pass
            and auc_gain_lower is not None
            and auc_gain_lower >= float(min_auc_lower)
        )
    if min_accuracy_lower is not None:
        predictive_threshold_pass = (
            predictive_threshold_pass
            and accuracy_gain_lower is not None
            and accuracy_gain_lower >= float(min_accuracy_lower)
        )
    predictive_floor_pass = True
    if max_negative_auc is not None:
        predictive_floor_pass = predictive_floor_pass and auc_gain is not None and auc_gain >= float(max_negative_auc)
    if max_negative_accuracy is not None:
        predictive_floor_pass = (
            predictive_floor_pass
            and accuracy_gain is not None
            and accuracy_gain >= float(max_negative_accuracy)
        )

    within_bin_pass = within_bin is not None and within_bin >= min_within_bin
    decode_gain_pass = trigger_gain is not None and trigger_gain >= min_trigger_gain
    decode_scalar_pass = trigger_vs_scalar is not None and trigger_vs_scalar >= min_trigger_vs_scalar
    calls_ratio_pass = calls_ratio is not None and calls_ratio <= max_calls_ratio

    weak_reasons = []
    if not predictive_threshold_pass:
        weak_reasons.append("predictive_threshold")
    if not predictive_floor_pass:
        weak_reasons.append("predictive_floor")
    if not within_bin_pass:
        weak_reasons.append("within_bin")
    if not decode_gain_pass:
        weak_reasons.append("decode_baseline")
    if not decode_scalar_pass:
        weak_reasons.append("decode_scalar")
    if not calls_ratio_pass:
        weak_reasons.append("decode_budget")

    margins = [
        auc_gain - min_auc if auc_gain is not None else None,
        accuracy_gain - min_accuracy if accuracy_gain is not None else None,
        within_bin - min_within_bin if within_bin is not None else None,
        trigger_gain - min_trigger_gain if trigger_gain is not None else None,
        trigger_vs_scalar - min_trigger_vs_scalar if trigger_vs_scalar is not None else None,
        max_calls_ratio - calls_ratio if calls_ratio is not None else None,
    ]
    smallest_margin = _safe_min(margins)

    if weak_reasons:
        row_status = "weak"
    elif smallest_margin is not None and smallest_margin <= 0.01:
        row_status = "boundary"
    else:
        row_status = "stable"

    return {
        "run_name": row.get("run_name"),
        "regime": row.get("regime"),
        "seed": row.get("seed"),
        "model_path": row.get("model_path"),
        "dataset_name": row.get("dataset_name"),
        "predictive_auc_gain": auc_gain,
        "predictive_accuracy_gain": accuracy_gain,
        "predictive_auc_gain_lower95": auc_gain_lower,
        "predictive_accuracy_gain_lower95": accuracy_gain_lower,
        "within_bin_best_delta_acc_mean": within_bin,
        "decode_trigger_gain_over_baseline": trigger_gain,
        "decode_trigger_vs_best_scalar": trigger_vs_scalar,
        "decode_calls_ratio_vs_always_sc": calls_ratio,
        "predictive_threshold_pass": predictive_threshold_pass,
        "predictive_floor_pass": predictive_floor_pass,
        "within_bin_pass": within_bin_pass,
        "decode_gain_pass": decode_gain_pass,
        "decode_scalar_pass": decode_scalar_pass,
        "decode_budget_pass": calls_ratio_pass,
        "row_status": row_status,
        "smallest_margin": smallest_margin,
        "weak_reasons": ",".join(weak_reasons),
    }


def _group_summary(
    rows: list[dict[str, Any]],
    assessments_by_run: dict[str, dict[str, Any]],
    group_fields: tuple[str, ...],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in group_fields)].append(row)

    summaries = []
    for key in sorted(grouped.keys(), key=lambda item: tuple(str(v) for v in item)):
        items = grouped[key]
        assessments = [assessments_by_run[str(item["run_name"])] for item in items]
        entry = {field: value for field, value in zip(group_fields, key)}
        entry.update(
            {
                "n_runs": len(items),
                "seeds": ",".join(str(item.get("seed")) for item in sorted(items, key=lambda row: int(str(row.get("seed", 0))))),
                "mean_predictive_auc_gain": _safe_mean([_to_float(item.get("predictive_auc_gain")) for item in items]),
                "min_predictive_auc_gain": _safe_min([_to_float(item.get("predictive_auc_gain")) for item in items]),
                "mean_predictive_accuracy_gain": _safe_mean([_to_float(item.get("predictive_accuracy_gain")) for item in items]),
                "min_predictive_accuracy_gain": _safe_min([_to_float(item.get("predictive_accuracy_gain")) for item in items]),
                "mean_within_bin_delta_acc_mean": _safe_mean([_to_float(item.get("within_bin_best_delta_acc_mean")) for item in items]),
                "min_within_bin_delta_acc_mean": _safe_min([_to_float(item.get("within_bin_best_delta_acc_mean")) for item in items]),
                "mean_decode_trigger_gain_over_baseline": _safe_mean([_to_float(item.get("decode_trigger_gain_over_baseline")) for item in items]),
                "min_decode_trigger_gain_over_baseline": _safe_min([_to_float(item.get("decode_trigger_gain_over_baseline")) for item in items]),
                "mean_decode_trigger_vs_best_scalar": _safe_mean([_to_float(item.get("decode_trigger_vs_best_scalar")) for item in items]),
                "min_decode_trigger_vs_best_scalar": _safe_min([_to_float(item.get("decode_trigger_vs_best_scalar")) for item in items]),
                "mean_decode_calls_ratio_vs_always_sc": _safe_mean(
                    [
                        None
                        if _to_float(item.get("decode_trigger_avg_calls")) is None
                        or _to_float(item.get("decode_always_avg_calls")) in (None, 0.0)
                        else float(_to_float(item.get("decode_trigger_avg_calls"))) / float(_to_float(item.get("decode_always_avg_calls")))
                        for item in items
                    ]
                ),
                "max_decode_calls_ratio_vs_always_sc": _safe_max(
                    [
                        None
                        if _to_float(item.get("decode_trigger_avg_calls")) is None
                        or _to_float(item.get("decode_always_avg_calls")) in (None, 0.0)
                        else float(_to_float(item.get("decode_trigger_avg_calls"))) / float(_to_float(item.get("decode_always_avg_calls")))
                        for item in items
                    ]
                ),
                "weak_runs": ",".join(assessment["run_name"] for assessment in assessments if assessment["row_status"] == "weak"),
                "boundary_runs": ",".join(
                    assessment["run_name"] for assessment in assessments if assessment["row_status"] == "boundary"
                ),
                "all_rows_strict_pass": all(assessment["row_status"] != "weak" for assessment in assessments),
                "all_rows_stable": all(assessment["row_status"] == "stable" for assessment in assessments),
            }
        )
        summaries.append(entry)
    return summaries


def build_paper_final_summary_payload(
    rows: list[dict[str, Any]],
    checklist: dict[str, Any],
    protocol: dict[str, Any],
    *,
    protocol_path: Path,
) -> dict[str, Any]:
    assessments = [_assess_run(row, protocol) for row in rows]
    assessments_by_run = {str(item["run_name"]): item for item in assessments}
    weak_runs = [item for item in assessments if item["row_status"] == "weak"]
    boundary_runs = [item for item in assessments if item["row_status"] == "boundary"]

    slice_summary = _group_summary(rows, assessments_by_run, ("model_path", "dataset_name"))
    model_summary = _group_summary(rows, assessments_by_run, ("model_path",))
    dataset_summary = _group_summary(rows, assessments_by_run, ("dataset_name",))

    proof_status = str(checklist.get("overall_status", "unknown"))
    if proof_status != "proof_ready":
        claim_level = "not_ready_for_final_core_claim"
        recommended_claim = (
            "Use strong empirical support wording only and do not present the current package as the final core paper result."
        )
    elif weak_runs:
        claim_level = "qualified_core_claim"
        recommended_claim = (
            "Use the narrow paper framing: zero-shot math, scalar-controlled provenance geometry, and matched-compute routing. "
            "Call out weak predictive slices explicitly rather than claiming uniform predictive stability."
        )
    elif boundary_runs:
        claim_level = "core_claim_ready_with_boundary_slices"
        recommended_claim = (
            "Core claim is usable, but note a few near-threshold slices and avoid stronger generalization language."
        )
    else:
        claim_level = "core_claim_ready"
        recommended_claim = (
            "Core zero-shot math claim is stable enough to present as the main empirical result."
        )

    notes = []
    if weak_runs:
        notes.append("Weak slices are concentrated in predictive metrics rather than decode efficiency.")
    if any("SVAMP" in str(item.get("dataset_name")) for item in weak_runs):
        notes.append("SVAMP remains the main boundary dataset in the current package.")
    if any("meta-llama" in str(item.get("model_path", "")).lower() for item in weak_runs):
        notes.append("Meta-Llama-3.1-8B-Instruct is the model family to watch in the final paper framing.")
    if not notes:
        notes.append("No weak slices were detected under the current final protocol.")

    return {
        "protocol_path": str(protocol_path),
        "proof_status": proof_status,
        "claim_level": claim_level,
        "recommended_claim": recommended_claim,
        "paper_framing": "zero-shot math + scalar-controlled provenance geometry + matched-compute trigger gain",
        "scoped_runs": len(rows),
        "summary": {
            "mean_predictive_auc_gain": _safe_mean([_to_float(row.get("predictive_auc_gain")) for row in rows]),
            "mean_predictive_accuracy_gain": _safe_mean([_to_float(row.get("predictive_accuracy_gain")) for row in rows]),
            "mean_within_bin_delta_acc_mean": _safe_mean(
                [_to_float(row.get("within_bin_best_delta_acc_mean")) for row in rows]
            ),
            "mean_decode_trigger_gain_over_baseline": _safe_mean(
                [_to_float(row.get("decode_trigger_gain_over_baseline")) for row in rows]
            ),
            "mean_decode_trigger_vs_best_scalar": _safe_mean(
                [_to_float(row.get("decode_trigger_vs_best_scalar")) for row in rows]
            ),
            "mean_decode_calls_ratio_vs_always_sc": _safe_mean(
                [item.get("decode_calls_ratio_vs_always_sc") for item in assessments]
            ),
        },
        "weak_runs": weak_runs,
        "boundary_runs": boundary_runs,
        "notes": notes,
        "slice_summary": slice_summary,
        "model_summary": model_summary,
        "dataset_summary": dataset_summary,
        "run_assessment": assessments,
    }


def _write_markdown(path: Path, payload: dict[str, Any]) -> None:
    summary = payload.get("summary", {})
    lines = [
        "# Paper Final Summary",
        "",
        f"- proof_status: `{payload['proof_status']}`",
        f"- claim_level: `{payload['claim_level']}`",
        f"- scoped_runs: `{payload['scoped_runs']}`",
        f"- paper_framing: `{payload['paper_framing']}`",
        "",
        "## Recommended Claim",
        "",
        f"- {payload['recommended_claim']}",
        "",
        "## Overall Metrics",
        "",
        f"- mean_predictive_auc_gain: `{summary.get('mean_predictive_auc_gain')}`",
        f"- mean_predictive_accuracy_gain: `{summary.get('mean_predictive_accuracy_gain')}`",
        f"- mean_within_bin_delta_acc_mean: `{summary.get('mean_within_bin_delta_acc_mean')}`",
        f"- mean_decode_trigger_gain_over_baseline: `{summary.get('mean_decode_trigger_gain_over_baseline')}`",
        f"- mean_decode_trigger_vs_best_scalar: `{summary.get('mean_decode_trigger_vs_best_scalar')}`",
        f"- mean_decode_calls_ratio_vs_always_sc: `{summary.get('mean_decode_calls_ratio_vs_always_sc')}`",
        "",
        "## Notes",
        "",
    ]
    for note in payload.get("notes", []):
        lines.append(f"- {note}")

    lines.extend(["", "## Weak Runs", ""])
    if payload.get("weak_runs"):
        for row in payload["weak_runs"]:
            lines.append(
                "- "
                + f"{row['run_name']}: reasons={row['weak_reasons'] or 'none'}, "
                + f"auc_gain={row['predictive_auc_gain']}, acc_gain={row['predictive_accuracy_gain']}, "
                + f"within_bin={row['within_bin_best_delta_acc_mean']}, "
                + f"trigger_gain={row['decode_trigger_gain_over_baseline']}, "
                + f"trigger_vs_best_scalar={row['decode_trigger_vs_best_scalar']}"
            )
    else:
        lines.append("- none")

    lines.extend(["", "## Boundary Runs", ""])
    if payload.get("boundary_runs"):
        for row in payload["boundary_runs"]:
            lines.append(
                "- "
                + f"{row['run_name']}: smallest_margin={row['smallest_margin']}, "
                + f"auc_gain={row['predictive_auc_gain']}, acc_gain={row['predictive_accuracy_gain']}, "
                + f"trigger_vs_best_scalar={row['decode_trigger_vs_best_scalar']}"
            )
    else:
        lines.append("- none")

    lines.extend(["", "## Slice Summary", ""])
    for row in payload.get("slice_summary", []):
        lines.append(
            "- "
            + f"{row.get('model_path')} | {row.get('dataset_name')}: "
            + f"seeds={row.get('seeds')}, "
            + f"mean_auc_gain={row.get('mean_predictive_auc_gain')}, "
            + f"mean_acc_gain={row.get('mean_predictive_accuracy_gain')}, "
            + f"mean_trigger_vs_best_scalar={row.get('mean_decode_trigger_vs_best_scalar')}, "
            + f"weak_runs={row.get('weak_runs') or 'none'}, "
            + f"boundary_runs={row.get('boundary_runs') or 'none'}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_paper_final_bundle(runs_root: Path, output_dir: Path, protocol_path: Path) -> dict[str, Any]:
    checklist = build_proof_report(runs_root=runs_root, output_dir=output_dir, protocol_path=protocol_path)
    protocol = load_yaml(protocol_path)
    scoped_rows = [
        row for row in _load_csv_rows(output_dir / "proof_run_index_scoped.csv") if str(row.get("artifacts_complete", "")).lower() == "true"
    ]
    payload = build_paper_final_summary_payload(
        scoped_rows,
        checklist,
        protocol,
        protocol_path=protocol_path,
    )

    save_json(output_dir / "paper_final_summary.json", payload)
    _write_markdown(output_dir / "paper_final_summary.md", payload)
    _write_csv(output_dir / "paper_final_slice_summary.csv", payload["slice_summary"])
    _write_csv(output_dir / "paper_final_model_summary.csv", payload["model_summary"])
    _write_csv(output_dir / "paper_final_dataset_summary.csv", payload["dataset_summary"])
    _write_csv(output_dir / "paper_final_run_assessment.csv", payload["run_assessment"])
    return payload


def parse_args() -> argparse.Namespace:
    repo_root = _repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-root",
        default=str(repo_root / "provenance_gsm8k" / "outputs" / "runs"),
    )
    ap.add_argument(
        "--output-dir",
        default=str(repo_root / "results" / "proof_zs_paper_final"),
    )
    ap.add_argument(
        "--protocol",
        default=str(repo_root / "provenance_gsm8k" / "configs" / "proof_protocol_zeroshot_paper_final.yaml"),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_paper_final_bundle(
        runs_root=Path(args.runs_root),
        output_dir=Path(args.output_dir),
        protocol_path=Path(args.protocol),
    )
    print(f"[paper-final] claim_level={payload['claim_level']}")
    print(f"[paper-final] summary={Path(args.output_dir) / 'paper_final_summary.md'}")


if __name__ == "__main__":
    main()
