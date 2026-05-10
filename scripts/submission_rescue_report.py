#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


PREDICTIVE_MIN_AUC_GAIN = 0.02
PREDICTIVE_MIN_ACCURACY_GAIN = 0.01
DECODE_MIN_GAIN_OVER_BEST_SCALAR = 0.005


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(mean(xs)) if xs else None


def safe_min(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(min(xs)) if xs else None


def fmt(value: Any, digits: int = 4) -> str:
    numeric = safe_float(value)
    if numeric is None:
        return "NA"
    return f"{numeric:.{digits}f}"


def model_label(model_path: str, run_name: str = "") -> str:
    text = f"{model_path} {run_name}".lower()
    if "qwen" in text:
        return "Qwen2.5-7B"
    if "llama" in text:
        return "Llama-3.1-8B"
    return model_path.split("/")[-1] if model_path else "unknown"


def dataset_label(dataset_name: str, run_name: str = "") -> str:
    text = f"{dataset_name} {run_name}".lower()
    if "svamp" in text:
        return "SVAMP"
    if "gsm8k" in text:
        return "GSM8K"
    return dataset_name.split("/")[-1] if dataset_name else "unknown"


def parse_seed(run_name: str, cfg: dict[str, Any]) -> int | None:
    seed = cfg.get("seed")
    if seed is not None:
        return int(seed)
    match = re.search(r"_s(\d+)_", run_name)
    return int(match.group(1)) if match else None


def infer_mode(run_name: str, cfg: dict[str, Any], pca_summary: dict[str, Any]) -> str:
    lowered = run_name.lower()
    if "submission_standard_pca" in lowered:
        return "submission_standard_pca"
    if "submission_resid_linear" in lowered:
        return "submission_resid_linear"
    if "submission_resid_qi" in lowered:
        return "submission_resid_qi"

    decompose_cfg = cfg.get("decompose", {}) if isinstance(cfg, dict) else {}
    pca_mode = str(
        decompose_cfg.get("pca_mode")
        or pca_summary.get("pca_mode")
        or pca_summary.get("residualization", {}).get("mode")
        or "standard"
    ).lower()
    residual = pca_summary.get("residualization", {}) if isinstance(pca_summary, dict) else {}
    quad = decompose_cfg.get("residualize_include_quadratic")
    inter = decompose_cfg.get("residualize_include_interactions")
    if quad is None:
        names = residual.get("feature_names", [])
        quad = any("^2" in str(name) for name in names)
    if inter is None:
        names = residual.get("feature_names", [])
        inter = any("*" in str(name) for name in names)

    if "paper_final" in lowered:
        if pca_mode in {"scalar_residualized", "residualized", "residualized_pca"}:
            return "paper_final_resid_qi" if quad or inter else "paper_final_resid_linear"
        return "paper_final_standard_pca"

    if pca_mode in {"scalar_residualized", "residualized", "residualized_pca"}:
        return "legacy_resid_qi" if quad or inter else "legacy_resid_linear"
    return "legacy_standard_pca"


def split_pass_fraction(predictive: dict[str, Any]) -> float | None:
    splits = predictive.get("splits", [])
    if not splits:
        return None
    passed = 0
    total = 0
    for split in splits:
        improvement = split.get("improvement", {})
        auc_gain = safe_float(improvement.get("auc_gain"))
        acc_gain = safe_float(improvement.get("accuracy_gain"))
        if auc_gain is None or acc_gain is None:
            continue
        total += 1
        if auc_gain >= PREDICTIVE_MIN_AUC_GAIN and acc_gain >= PREDICTIVE_MIN_ACCURACY_GAIN:
            passed += 1
    return float(passed) / float(total) if total else None


def extract_run(run_dir: Path) -> dict[str, Any] | None:
    cfg = load_json(run_dir / "config.snapshot.json")
    collect = load_json(run_dir / "collect_summary.json")
    predictive = load_json(run_dir / "predictive_models.json")
    decode = load_json(run_dir / "decode_ablation.json")
    within = load_json(run_dir / "within_bin.json")
    pca_summary = load_json(run_dir / "pca_summary.json")
    supervised_summary = load_json(run_dir / "supervised_summary.json")

    if not collect or not predictive or not decode:
        return None

    dataset_cfg = cfg.get("dataset", {}) or collect.get("dataset", {}) or {}
    model_path = str(cfg.get("model", {}).get("model_path") or collect.get("model_path") or "")
    accuracies = decode.get("accuracy", {})
    efficiency = decode.get("efficiency", {})
    calls = decode.get("avg_calls_per_sample", {})
    router_auc = decode.get("router_family_auc", {})
    residual = pca_summary.get("residualization", {})

    scalar_results = within.get("scalar_results", {})
    within_values = [
        safe_float(payload.get("summary", {}).get("delta_acc_mean"))
        for payload in scalar_results.values()
        if isinstance(payload, dict)
    ]

    trigger_acc = safe_float(accuracies.get("trigger_sc"))
    hidden_acc = safe_float(accuracies.get("trigger_sc_hidden_probe"))
    best_scalar_acc = safe_float(efficiency.get("best_scalar_trigger_accuracy"))
    trigger_calls = safe_float(calls.get("trigger_sc"))
    always_calls = safe_float(calls.get("always_sc"))
    call_ratio = None
    if trigger_calls is not None and always_calls not in (None, 0.0):
        call_ratio = trigger_calls / always_calls

    auc_gain = safe_float(predictive.get("improvement", {}).get("auc_gain"))
    acc_gain = safe_float(predictive.get("improvement", {}).get("accuracy_gain"))
    frontier_gain = safe_float(efficiency.get("frontier_gain_over_best_scalar"))
    primary_gain = safe_float(efficiency.get("trigger_sc_gain_over_best_scalar"))
    matched_gain = safe_float(efficiency.get("trigger_sc_gain_over_best_scalar_matched_budget"))

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "mode": infer_mode(run_dir.name, cfg, pca_summary),
        "seed": parse_seed(run_dir.name, cfg),
        "model": model_label(model_path, run_dir.name),
        "model_path": model_path,
        "dataset": dataset_label(str(dataset_cfg.get("name", "")), run_dir.name),
        "dataset_name": dataset_cfg.get("name"),
        "n_records": collect.get("n_records"),
        "collect_accuracy": safe_float(collect.get("accuracy")),
        "predictive_auc_gain": auc_gain,
        "predictive_accuracy_gain": acc_gain,
        "predictive_split_pass_fraction": split_pass_fraction(predictive),
        "predictive_auc_lower95": safe_float(predictive.get("bootstrap", {}).get("auc_gain", {}).get("lower")),
        "predictive_accuracy_lower95": safe_float(
            predictive.get("bootstrap", {}).get("accuracy_gain", {}).get("lower")
        ),
        "predictive_ece_gain": safe_float(predictive.get("improvement", {}).get("ece_gain")),
        "predictive_log_loss_gain": safe_float(predictive.get("improvement", {}).get("log_loss_gain")),
        "within_bin_best_delta": safe_max(within_values),
        "decode_baseline_accuracy": safe_float(accuracies.get("baseline_single")),
        "decode_trigger_accuracy": trigger_acc,
        "decode_always_sc_accuracy": safe_float(accuracies.get("always_sc")),
        "decode_hidden_probe_accuracy": hidden_acc,
        "decode_best_scalar_accuracy": best_scalar_acc,
        "decode_best_scalar_name": efficiency.get("best_scalar_trigger_name"),
        "decode_gain_over_baseline": safe_float(efficiency.get("trigger_sc_gain_over_baseline")),
        "decode_primary_gain_over_best_scalar": primary_gain,
        "decode_matched_gain_over_best_scalar": matched_gain,
        "decode_frontier_gain_over_best_scalar": frontier_gain,
        "decode_frontier_area_gain": safe_float(efficiency.get("frontier_area_gain_over_best_scalar")),
        "decode_frontier_positive_fraction": safe_float(
            efficiency.get("frontier_positive_budget_fraction_over_best_scalar")
        ),
        "decode_calls_ratio_vs_always_sc": call_ratio,
        "hidden_probe_minus_provenance": (
            None if hidden_acc is None or trigger_acc is None else hidden_acc - trigger_acc
        ),
        "hidden_probe_minus_best_scalar": (
            None if hidden_acc is None or best_scalar_acc is None else hidden_acc - best_scalar_acc
        ),
        "router_auc_provenance": safe_float(router_auc.get("scalar_plus_provenance")),
        "router_auc_hidden_probe": safe_float(router_auc.get("hidden_probe")),
        "router_auc_scalar_margin": safe_float(router_auc.get("scalar_margin")),
        "router_auc_scalar_entropy": safe_float(router_auc.get("scalar_entropy")),
        "pca_mode": pca_summary.get("pca_mode") or residual.get("mode"),
        "pca_scalar_r2_total": safe_float(residual.get("scalar_explained_variance_r2_total")),
        "pca_projection_ratio": projection_ratio(residual),
        "supervised_test_auc": safe_float(supervised_summary.get("test_auc")),
        "supervised_test_accuracy": safe_float(supervised_summary.get("test_accuracy")),
        "predictive_pass": bool(
            auc_gain is not None
            and acc_gain is not None
            and auc_gain >= PREDICTIVE_MIN_AUC_GAIN
            and acc_gain >= PREDICTIVE_MIN_ACCURACY_GAIN
        ),
        "decode_frontier_pass": bool(
            frontier_gain is not None and frontier_gain >= DECODE_MIN_GAIN_OVER_BEST_SCALAR
        ),
        "decode_primary_pass": bool(
            primary_gain is not None and primary_gain >= DECODE_MIN_GAIN_OVER_BEST_SCALAR
        ),
    }


def safe_max(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    return float(max(xs)) if xs else None


def projection_ratio(residual: dict[str, Any]) -> float | None:
    projection = safe_float(residual.get("projection_mean_energy"))
    remaining = safe_float(residual.get("residual_mean_energy"))
    if projection is None or remaining is None or projection + remaining == 0.0:
        return None
    return projection / (projection + remaining)


def scan_runs(runs_root: Path) -> list[dict[str, Any]]:
    rows = []
    for run_dir in sorted(path for path in runs_root.iterdir() if path.is_dir()):
        row = extract_run(run_dir)
        if row is None:
            continue
        if row["dataset"] not in {"SVAMP", "GSM8K"}:
            continue
        rows.append(row)
    return rows


def group_summary(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(field) for field in fields)].append(row)

    summaries = []
    for key, items in sorted(grouped.items(), key=lambda item: tuple(str(v) for v in item[0])):
        entry = {field: value for field, value in zip(fields, key)}
        entry.update(
            {
                "n_runs": len(items),
                "seeds": ",".join(str(row.get("seed")) for row in sorted(items, key=lambda r: int(r.get("seed") or 0))),
                "mean_predictive_auc_gain": safe_mean([row.get("predictive_auc_gain") for row in items]),
                "min_predictive_auc_gain": safe_min([row.get("predictive_auc_gain") for row in items]),
                "mean_predictive_accuracy_gain": safe_mean([row.get("predictive_accuracy_gain") for row in items]),
                "min_predictive_accuracy_gain": safe_min([row.get("predictive_accuracy_gain") for row in items]),
                "mean_predictive_split_pass_fraction": safe_mean(
                    [row.get("predictive_split_pass_fraction") for row in items]
                ),
                "mean_decode_frontier_gain_over_best_scalar": safe_mean(
                    [row.get("decode_frontier_gain_over_best_scalar") for row in items]
                ),
                "min_decode_frontier_gain_over_best_scalar": safe_min(
                    [row.get("decode_frontier_gain_over_best_scalar") for row in items]
                ),
                "mean_decode_primary_gain_over_best_scalar": safe_mean(
                    [row.get("decode_primary_gain_over_best_scalar") for row in items]
                ),
                "mean_hidden_probe_minus_provenance": safe_mean(
                    [row.get("hidden_probe_minus_provenance") for row in items]
                ),
                "mean_router_auc_provenance": safe_mean([row.get("router_auc_provenance") for row in items]),
                "mean_router_auc_hidden_probe": safe_mean([row.get("router_auc_hidden_probe") for row in items]),
                "predictive_pass_fraction": safe_mean([1.0 if row.get("predictive_pass") else 0.0 for row in items]),
                "decode_frontier_pass_fraction": safe_mean(
                    [1.0 if row.get("decode_frontier_pass") else 0.0 for row in items]
                ),
            }
        )
        summaries.append(entry)
    return summaries


def paired_mode_deltas(rows: list[dict[str, Any]], left_mode: str, right_mode: str) -> list[dict[str, Any]]:
    by_key: dict[tuple[Any, Any, Any], dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if row["mode"] not in {left_mode, right_mode}:
            continue
        key = (row["model"], row["dataset"], row["seed"])
        by_key[key][row["mode"]] = row

    deltas = []
    for (model, dataset, seed), bundle in sorted(by_key.items()):
        left = bundle.get(left_mode)
        right = bundle.get(right_mode)
        if not left or not right:
            continue
        deltas.append(
            {
                "model": model,
                "dataset": dataset,
                "seed": seed,
                "left_mode": left_mode,
                "right_mode": right_mode,
                "auc_gain_delta": subtract(right.get("predictive_auc_gain"), left.get("predictive_auc_gain")),
                "accuracy_gain_delta": subtract(
                    right.get("predictive_accuracy_gain"), left.get("predictive_accuracy_gain")
                ),
                "decode_frontier_delta": subtract(
                    right.get("decode_frontier_gain_over_best_scalar"),
                    left.get("decode_frontier_gain_over_best_scalar"),
                ),
                "decode_trigger_accuracy_delta": subtract(
                    right.get("decode_trigger_accuracy"),
                    left.get("decode_trigger_accuracy"),
                ),
            }
        )
    return deltas


def subtract(a: Any, b: Any) -> float | None:
    aa = safe_float(a)
    bb = safe_float(b)
    if aa is None or bb is None:
        return None
    return aa - bb


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def markdown_table(rows: list[dict[str, Any]], columns: list[tuple[str, str]]) -> list[str]:
    if not rows:
        return ["_No rows available._"]
    lines = [
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for key, _ in columns:
            value = row.get(key)
            values.append(fmt(value) if isinstance(value, float) else str(value if value is not None else "NA"))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def build_recommendations(rows: list[dict[str, Any]], mode_summary: list[dict[str, Any]]) -> list[str]:
    recommendations = []
    current_svamp = [
        row
        for row in rows
        if row["mode"] == "paper_final_resid_qi" and row["dataset"] == "SVAMP"
    ]
    llama_svamp = [row for row in current_svamp if row["model"] == "Llama-3.1-8B"]
    qwen_svamp = [row for row in current_svamp if row["model"] == "Qwen2.5-7B"]

    if llama_svamp:
        llama_auc = safe_mean([row["predictive_auc_gain"] for row in llama_svamp])
        llama_acc = safe_mean([row["predictive_accuracy_gain"] for row in llama_svamp])
        if (
            llama_auc is not None
            and llama_acc is not None
            and (llama_auc < PREDICTIVE_MIN_AUC_GAIN or llama_acc < PREDICTIVE_MIN_ACCURACY_GAIN)
        ):
            recommendations.append(
                "Do not submit the current scalar-residualized PCA result as a broad core claim; "
                "Llama+SVAMP fails the predictive novelty gate."
            )

    if qwen_svamp:
        qwen_decode = safe_mean([row["decode_frontier_gain_over_best_scalar"] for row in qwen_svamp])
        qwen_hidden = safe_mean([row["hidden_probe_minus_provenance"] for row in qwen_svamp])
        if qwen_decode is not None and qwen_decode < DECODE_MIN_GAIN_OVER_BEST_SCALAR:
            recommendations.append(
                "Treat Qwen+SVAMP as a routing baseline problem: provenance predicts errors, "
                "but the decode trigger is not consistently better than the best scalar trigger."
            )
        if qwen_hidden is not None and qwen_hidden > 0:
            recommendations.append(
                "Add hidden-probe comparisons to the paper tables; reviewers will ask why PCA routing is preferable "
                "when hidden_probe beats provenance on Qwen+SVAMP."
            )

    standard_rows = [
        row
        for row in rows
        if row["mode"] in {"legacy_standard_pca", "submission_standard_pca"} and row["dataset"] == "SVAMP"
    ]
    final_rows = [row for row in rows if row["mode"] == "paper_final_resid_qi" and row["dataset"] == "SVAMP"]
    if standard_rows and final_rows:
        recommendations.append(
            "Prioritize the standard-PCA versus residualized-PCA ablation before any rewrite; existing paired seed-42 runs "
            "already show that scalar residualization removed useful SVAMP signal."
        )
    else:
        recommendations.append(
            "Run the submission rescue matrix first; the current package lacks enough representation ablations to defend "
            "why scalar residualization is the right construction."
        )

    if not mode_summary:
        recommendations.append("No complete runs were found for rescue reporting.")
    return recommendations


def write_markdown(
    path: Path,
    rows: list[dict[str, Any]],
    slice_summary: list[dict[str, Any]],
    mode_summary: list[dict[str, Any]],
    paired: list[dict[str, Any]],
) -> None:
    recommendations = build_recommendations(rows, mode_summary)
    current_summary = [
        row
        for row in slice_summary
        if row.get("mode") == "paper_final_resid_qi" and row.get("dataset") == "SVAMP"
    ]
    svamp_mode_summary = [row for row in mode_summary if row.get("dataset") == "SVAMP"]

    lines = [
        "# Submission Rescue Report",
        "",
        "## Decision",
        "",
    ]
    lines.extend(f"- {item}" for item in recommendations)
    lines.extend(
        [
            "",
            "## Current Paper-Final SVAMP Slices",
            "",
            *markdown_table(
                current_summary,
                [
                    ("model", "model"),
                    ("n_runs", "runs"),
                    ("mean_predictive_auc_gain", "mean_auc_gain"),
                    ("mean_predictive_accuracy_gain", "mean_acc_gain"),
                    ("predictive_pass_fraction", "pred_pass_frac"),
                    ("mean_decode_frontier_gain_over_best_scalar", "frontier_vs_scalar"),
                    ("decode_frontier_pass_fraction", "decode_pass_frac"),
                    ("mean_hidden_probe_minus_provenance", "hidden_minus_prov"),
                ],
            ),
            "",
            "## Representation Mode Summary",
            "",
            *markdown_table(
                svamp_mode_summary,
                [
                    ("mode", "mode"),
                    ("model", "model"),
                    ("n_runs", "runs"),
                    ("seeds", "seeds"),
                    ("mean_predictive_auc_gain", "mean_auc_gain"),
                    ("mean_predictive_accuracy_gain", "mean_acc_gain"),
                    ("mean_decode_frontier_gain_over_best_scalar", "frontier_vs_scalar"),
                    ("mean_decode_primary_gain_over_best_scalar", "primary_vs_scalar"),
                    ("mean_router_auc_provenance", "router_auc_prov"),
                    ("mean_router_auc_hidden_probe", "router_auc_hidden"),
                ],
            ),
            "",
            "## Paired Deltas",
            "",
            "Positive deltas mean the right-hand mode improved over the left-hand mode.",
            "",
            *markdown_table(
                paired,
                [
                    ("model", "model"),
                    ("dataset", "dataset"),
                    ("seed", "seed"),
                    ("left_mode", "left"),
                    ("right_mode", "right"),
                    ("auc_gain_delta", "delta_auc_gain"),
                    ("accuracy_gain_delta", "delta_acc_gain"),
                    ("decode_trigger_accuracy_delta", "delta_trigger_acc"),
                    ("decode_frontier_delta", "delta_frontier"),
                ],
            ),
            "",
            "## Next Run",
            "",
            "- Plan: `SUBMISSION_RESCUE_ACTION=plan bash scripts/run_submission_rescue.sh`",
            "- Submit: `SUBMISSION_RESCUE_ACTION=submit bash scripts/run_submission_rescue.sh`",
            "- Refresh report only: `SUBMISSION_RESCUE_ACTION=report bash scripts/run_submission_rescue.sh`",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_report(runs_root: Path, output_dir: Path) -> dict[str, Any]:
    rows = scan_runs(runs_root)
    slice_summary = group_summary(rows, ("mode", "model", "dataset"))
    mode_summary = group_summary(rows, ("mode", "model", "dataset"))
    paired = []
    paired.extend(paired_mode_deltas(rows, "legacy_standard_pca", "paper_final_resid_qi"))
    paired.extend(paired_mode_deltas(rows, "submission_standard_pca", "submission_resid_qi"))
    paired.extend(paired_mode_deltas(rows, "submission_resid_linear", "submission_resid_qi"))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "submission_rescue_runs.csv", rows)
    write_csv(output_dir / "submission_rescue_slice_summary.csv", slice_summary)
    write_csv(output_dir / "submission_rescue_paired_deltas.csv", paired)
    payload = {
        "n_runs": len(rows),
        "n_slice_rows": len(slice_summary),
        "n_paired_deltas": len(paired),
        "recommendations": build_recommendations(rows, mode_summary),
        "runs": rows,
        "slice_summary": slice_summary,
        "paired_deltas": paired,
    }
    (output_dir / "submission_rescue_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_markdown(output_dir / "submission_rescue_report.md", rows, slice_summary, mode_summary, paired)
    return payload


def parse_args() -> argparse.Namespace:
    root = repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(root / "provenance_gsm8k" / "outputs" / "runs"))
    ap.add_argument("--output-dir", default=str(root / "results" / "submission_rescue"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    payload = build_report(Path(args.runs_root), Path(args.output_dir))
    print(f"[submission-rescue] runs={payload['n_runs']}")
    print(f"[submission-rescue] report={Path(args.output_dir) / 'submission_rescue_report.md'}")


if __name__ == "__main__":
    main()
