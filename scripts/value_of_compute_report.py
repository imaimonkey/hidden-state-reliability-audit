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

from provenance_gsm8k.src.analysis.proof_report import _expected_matrix, _scope_rows
from provenance_gsm8k.src.utils.io import load_yaml, save_json



def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(mean(xs)) if xs else None


def _safe_min(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(min(xs)) if xs else None


def _safe_max(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(max(xs)) if xs else None


def _normalize_slug(text: str) -> str:
    out = str(text).strip().lower()
    for old, new in (("/", "_"), ("-", "_"), (".", "_"), (":", "_")):
        out = out.replace(old, new)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def _infer_regime(cfg: dict[str, Any], run_name: str) -> str:
    prompt_cfg = cfg.get("prompt", {})
    if "use_fewshot" in prompt_cfg:
        return "fewshot" if bool(prompt_cfg.get("use_fewshot")) else "zeroshot"
    lowered = run_name.lower()
    if lowered.startswith("fs_") or "fewshot" in lowered:
        return "fewshot"
    if lowered.startswith("zs_") or "zeroshot" in lowered:
        return "zeroshot"
    return "unknown"


def _dataset_id(dataset: dict[str, Any]) -> str:
    name = str(dataset.get("name", "unknown"))
    config = str(dataset.get("config", "none"))
    split = str(dataset.get("split", "unknown"))
    return f"{name}|{config}|{split}"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _extract_run_row(run_dir: Path, required_artifacts: list[str]) -> dict[str, Any]:
    cfg = _load_json(run_dir / "config.snapshot.json") or {}
    compute_value = _load_json(run_dir / "compute_value_summary.json") or {}
    dataset_cfg = cfg.get("dataset", {}) or {}
    model_path = str(cfg.get("model", {}).get("model_path") or "unknown")
    primary_summary = compute_value.get("primary_budget_summary", {}) if isinstance(compute_value, dict) else {}
    predictive = primary_summary.get("predictive", {}) if isinstance(primary_summary, dict) else {}
    policy = primary_summary.get("policy", {}) if isinstance(primary_summary, dict) else {}
    labels = primary_summary.get("label_summary", {}) if isinstance(primary_summary, dict) else {}
    missing_artifacts = [name for name in required_artifacts if not (run_dir / name).exists()]
    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "artifacts_complete": len(missing_artifacts) == 0,
        "missing_artifacts": missing_artifacts,
        "seed": cfg.get("seed"),
        "regime": _infer_regime(cfg, run_dir.name),
        "model_path": model_path,
        "model_slug": _normalize_slug(model_path.split("/")[-1]),
        "dataset_name": dataset_cfg.get("name"),
        "dataset_config": dataset_cfg.get("config"),
        "dataset_split": dataset_cfg.get("split"),
        "dataset_id": _dataset_id(dataset_cfg),
        "dataset_limit": dataset_cfg.get("limit"),
        "decode_eval_limit": (cfg.get("decode", {}) or {}).get("eval_limit"),
        "primary_budget": compute_value.get("primary_budget"),
        "baseline_accuracy": compute_value.get("baseline_accuracy"),
        "positive_utility_rate": labels.get("positive_utility_rate"),
        "negative_utility_rate": labels.get("negative_utility_rate"),
        "provenance_auc_positive_utility": predictive.get("provenance_auc_positive_utility"),
        "scalar_auc_positive_utility": predictive.get("scalar_only_auc_positive_utility"),
        "hidden_probe_auc_positive_utility": predictive.get("hidden_probe_auc_positive_utility"),
        "provenance_auc_gain_over_scalar": predictive.get("provenance_auc_gain_over_scalar"),
        "provenance_best_accuracy": policy.get("provenance_best_accuracy"),
        "scalar_best_accuracy": policy.get("scalar_only_best_accuracy"),
        "hidden_probe_best_accuracy": policy.get("hidden_probe_best_accuracy"),
        "provenance_gain_over_baseline": policy.get("provenance_gain_over_baseline"),
        "provenance_gain_over_best_scalar": policy.get("provenance_gain_over_best_scalar"),
        "provenance_calls_ratio_vs_always": policy.get("provenance_calls_ratio_vs_always"),
        "provenance_rescue_recall": policy.get("provenance_rescue_recall"),
        "provenance_trigger_harm_rate": policy.get("provenance_trigger_harm_rate"),
    }


def _assess_run(row: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    req = protocol.get("requirements", {}) or {}
    cv_req = req.get("compute_value", {}) or {}
    auc_gain = row.get("provenance_auc_gain_over_scalar")
    gain_baseline = row.get("provenance_gain_over_baseline")
    gain_scalar = row.get("provenance_gain_over_best_scalar")
    calls_ratio = row.get("provenance_calls_ratio_vs_always")
    positive_rate = row.get("positive_utility_rate")

    min_auc_gain = float(cv_req.get("min_auc_gain_over_scalar", 0.0))
    min_gain_baseline = float(cv_req.get("min_gain_over_baseline", 0.0))
    min_gain_scalar = float(cv_req.get("min_gain_over_best_scalar", 0.0))
    max_calls_ratio = float(cv_req.get("max_avg_calls_ratio_vs_always_sc", 1.0))
    min_positive_rate = float(cv_req.get("min_positive_utility_rate", 0.0))

    auc_pass = auc_gain is not None and float(auc_gain) >= min_auc_gain
    baseline_pass = gain_baseline is not None and float(gain_baseline) >= min_gain_baseline
    scalar_pass = gain_scalar is not None and float(gain_scalar) >= min_gain_scalar
    budget_pass = calls_ratio is not None and float(calls_ratio) <= max_calls_ratio
    label_pass = positive_rate is not None and float(positive_rate) >= min_positive_rate

    weak_reasons = []
    if not auc_pass:
        weak_reasons.append("predictive_auc")
    if not baseline_pass:
        weak_reasons.append("policy_baseline")
    if not scalar_pass:
        weak_reasons.append("policy_scalar")
    if not budget_pass:
        weak_reasons.append("policy_budget")
    if not label_pass:
        weak_reasons.append("positive_rate")

    margins = [
        None if auc_gain is None else float(auc_gain) - min_auc_gain,
        None if gain_baseline is None else float(gain_baseline) - min_gain_baseline,
        None if gain_scalar is None else float(gain_scalar) - min_gain_scalar,
        None if calls_ratio is None else max_calls_ratio - float(calls_ratio),
        None if positive_rate is None else float(positive_rate) - min_positive_rate,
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
        "positive_utility_rate": positive_rate,
        "negative_utility_rate": row.get("negative_utility_rate"),
        "provenance_auc_gain_over_scalar": auc_gain,
        "provenance_gain_over_baseline": gain_baseline,
        "provenance_gain_over_best_scalar": gain_scalar,
        "provenance_calls_ratio_vs_always": calls_ratio,
        "auc_pass": auc_pass,
        "baseline_pass": baseline_pass,
        "scalar_pass": scalar_pass,
        "budget_pass": budget_pass,
        "label_pass": label_pass,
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

    out = []
    for key in sorted(grouped.keys(), key=lambda item: tuple(str(v) for v in item)):
        items = grouped[key]
        assessments = [assessments_by_run[str(item["run_name"])] for item in items]
        entry = {field: value for field, value in zip(group_fields, key)}
        entry.update(
            {
                "n_runs": len(items),
                "mean_positive_utility_rate": _safe_mean([item.get("positive_utility_rate") for item in items]),
                "mean_auc_gain_over_scalar": _safe_mean([item.get("provenance_auc_gain_over_scalar") for item in items]),
                "min_auc_gain_over_scalar": _safe_min([item.get("provenance_auc_gain_over_scalar") for item in items]),
                "mean_gain_over_baseline": _safe_mean([item.get("provenance_gain_over_baseline") for item in items]),
                "min_gain_over_baseline": _safe_min([item.get("provenance_gain_over_baseline") for item in items]),
                "mean_gain_over_best_scalar": _safe_mean([item.get("provenance_gain_over_best_scalar") for item in items]),
                "min_gain_over_best_scalar": _safe_min([item.get("provenance_gain_over_best_scalar") for item in items]),
                "mean_calls_ratio_vs_always": _safe_mean([item.get("provenance_calls_ratio_vs_always") for item in items]),
                "max_calls_ratio_vs_always": _safe_max([item.get("provenance_calls_ratio_vs_always") for item in items]),
                "weak_runs": ",".join(sorted(str(item["run_name"]) for item in assessments if item["row_status"] == "weak")),
            }
        )
        out.append(entry)
    return out


def build_value_of_compute_report(runs_root: Path, output_dir: Path, protocol_path: Path) -> dict[str, Any]:
    protocol = load_yaml(protocol_path)
    required_artifacts = list(protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", []))
    rows = []
    for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
        if not (run_dir / "config.snapshot.json").exists():
            continue
        rows.append(_extract_run_row(run_dir, required_artifacts))

    scoped_rows = _scope_rows(rows, protocol)
    assessments = [_assess_run(row, protocol) for row in scoped_rows]
    assessments_by_run = {str(row["run_name"]): row for row in assessments}
    complete_rows = [row for row in scoped_rows if row.get("artifacts_complete")]
    expected = _expected_matrix(protocol)
    expected_keys = {
        (
            item.get("regime"),
            item.get("seed"),
            item.get("model_path"),
            item.get("dataset_id"),
            item.get("dataset_limit"),
            item.get("decode_eval_limit"),
        )
        for item in expected
    }
    complete_keys = {
        (
            row.get("regime"),
            row.get("seed"),
            row.get("model_path"),
            row.get("dataset_id"),
            row.get("dataset_limit"),
            row.get("decode_eval_limit"),
        )
        for row in complete_rows
    }
    missing_expected = [item for item in expected if (
        item.get("regime"),
        item.get("seed"),
        item.get("model_path"),
        item.get("dataset_id"),
        item.get("dataset_limit"),
        item.get("decode_eval_limit"),
    ) not in complete_keys]

    cv_req = (protocol.get("requirements", {}) or {}).get("compute_value", {}) or {}
    robust_req = (protocol.get("requirements", {}) or {}).get("robustness", {}) or {}
    pass_fraction_target = float(cv_req.get("min_pass_fraction", 1.0))
    pass_fraction = (
        float(sum(1 for item in assessments if item["row_status"] != "weak")) / float(len(assessments))
        if assessments
        else 0.0
    )
    seed_count = len({row.get("seed") for row in complete_rows if row.get("seed") is not None})
    model_count = len({row.get("model_path") for row in complete_rows if row.get("model_path")})
    dataset_count = len({row.get("dataset_id") for row in complete_rows if row.get("dataset_id")})
    seed_pass = seed_count >= int(robust_req.get("min_seeds_per_regime", 1))
    model_pass = model_count >= int(robust_req.get("min_models", 1))
    dataset_pass = dataset_count >= int(robust_req.get("min_datasets", 1))
    overall_status = (
        "proof_ready"
        if len(missing_expected) == 0 and assessments and pass_fraction >= pass_fraction_target and seed_pass and model_pass and dataset_pass
        else "insufficient"
    )

    rows_csv = output_dir / "value_of_compute_rows.csv"
    assessments_csv = output_dir / "value_of_compute_assessments.csv"
    by_model_dataset_csv = output_dir / "value_of_compute_by_model_dataset.csv"
    by_dataset_csv = output_dir / "value_of_compute_by_dataset.csv"
    _write_csv(rows_csv, scoped_rows)
    _write_csv(assessments_csv, assessments)
    _write_csv(by_model_dataset_csv, _group_summary(scoped_rows, assessments_by_run, ("model_path", "dataset_name")))
    _write_csv(by_dataset_csv, _group_summary(scoped_rows, assessments_by_run, ("dataset_name",)))

    payload = {
        "overall_status": overall_status,
        "complete_runs": len(complete_rows),
        "expected_runs": len(expected),
        "pass_fraction": pass_fraction,
        "pass_fraction_target": pass_fraction_target,
        "seed_count": seed_count,
        "model_count": model_count,
        "dataset_count": dataset_count,
        "seed_pass": seed_pass,
        "model_pass": model_pass,
        "dataset_pass": dataset_pass,
        "missing_expected": missing_expected,
        "artifacts": {
            "rows_csv": str(rows_csv),
            "assessments_csv": str(assessments_csv),
            "by_model_dataset_csv": str(by_model_dataset_csv),
            "by_dataset_csv": str(by_dataset_csv),
        },
    }
    save_json(output_dir / "value_of_compute_report.json", payload)

    lines = [
        "# Value of Compute Report",
        "",
        f"- overall_status: `{overall_status}`",
        f"- complete_runs: `{len(complete_rows)}` / `{len(expected)}`",
        f"- pass_fraction: `{pass_fraction}` (target `{pass_fraction_target}`)",
        f"- seeds: `{seed_count}`",
        f"- models: `{model_count}`",
        f"- datasets: `{dataset_count}`",
        "",
        "## Gates",
        "",
        f"- seed_pass: `{seed_pass}`",
        f"- model_pass: `{model_pass}`",
        f"- dataset_pass: `{dataset_pass}`",
        "",
        "## Artifacts",
        "",
        f"- rows_csv: `{rows_csv}`",
        f"- assessments_csv: `{assessments_csv}`",
        f"- by_model_dataset_csv: `{by_model_dataset_csv}`",
        f"- by_dataset_csv: `{by_dataset_csv}`",
    ]
    if missing_expected:
        lines.extend(["", "## Missing Expected Runs", ""])
        for item in missing_expected[:24]:
            lines.append(
                f"- `{item.get('regime')}` seed `{item.get('seed')}` model `{item.get('model_path')}` dataset `{item.get('dataset_id')}`"
            )
    weak_rows = [item for item in assessments if item["row_status"] == "weak"]
    if weak_rows:
        lines.extend(["", "## Weak Runs", ""])
        for item in weak_rows[:24]:
            lines.append(f"- `{item['run_name']}`: `{item['weak_reasons']}`")
    (output_dir / "value_of_compute_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    ap.add_argument("--output-dir", default="results/proof_value_of_compute_core")
    ap.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol_value_of_compute_core.yaml")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_value_of_compute_report(
        runs_root=(ROOT / args.runs_root).resolve(),
        output_dir=(ROOT / args.output_dir).resolve(),
        protocol_path=(ROOT / args.protocol).resolve(),
    )
    print(f"[value-of-compute] status={payload['overall_status']}")
    print(f"[value-of-compute] report={Path(args.output_dir) / 'value_of_compute_report.md'}")


if __name__ == "__main__":
    main()
