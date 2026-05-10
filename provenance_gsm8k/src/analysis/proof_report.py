from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from typing import Any

from provenance_gsm8k.src.utils.io import load_yaml, save_json


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_mean(values: list[float | None]) -> float | None:
    xs = [float(v) for v in values if v is not None]
    if not xs:
        return None
    return float(mean(xs))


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


def _dataset_aliases(dataset: dict[str, Any]) -> set[str]:
    name = str(dataset.get("name", "")).strip()
    aliases = {name.lower()}
    if name:
        aliases.add(_normalize_slug(name))
        aliases.add(_normalize_slug(name.split("/")[-1]))
    config = str(dataset.get("config", "")).strip()
    split = str(dataset.get("split", "")).strip()
    if name and split:
        aliases.add(f"{name.lower()}|{str(config).lower()}|{split.lower()}")
    return {alias for alias in aliases if alias}


def _dataset_matches(dataset: dict[str, Any], selected: list[str]) -> bool:
    if not selected:
        return True
    aliases = _dataset_aliases(dataset)
    wanted = {item.strip().lower() for item in selected if item.strip()}
    return not aliases.isdisjoint(wanted)


def _normalize_selector_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    raise TypeError(f"Unsupported selector value: {value!r}")


def _resolve_regime_spec(name: str, spec: Any) -> dict[str, Any]:
    if isinstance(spec, str):
        return {"name": name, "config_path": spec, "datasets": []}
    if isinstance(spec, dict):
        config_path = spec.get("config") or spec.get("path")
        if not config_path:
            raise ValueError(f"Regime '{name}' must define 'config'.")
        return {
            "name": name,
            "config_path": str(config_path),
            "datasets": _normalize_selector_list(spec.get("datasets")),
        }
    raise TypeError(f"Unsupported regime spec for '{name}': {spec!r}")


def _collect_scalar_summary(within_bin: dict[str, Any] | None) -> tuple[str | None, float | None]:
    if not within_bin:
        return (None, None)
    scalar_results = within_bin.get("scalar_results", {})
    best_name = None
    best_value = None
    for scalar_name, payload in scalar_results.items():
        value = payload.get("summary", {}).get("delta_acc_mean")
        if value is None:
            continue
        if best_value is None or float(value) > float(best_value):
            best_name = str(scalar_name)
            best_value = float(value)
    return (best_name, best_value)


def _extract_run_row(run_dir: Path, required_artifacts: list[str]) -> dict[str, Any]:
    cfg = _load_json(run_dir / "config.snapshot.json") or {}
    collect = _load_json(run_dir / "collect_summary.json") or {}
    predictive = _load_json(run_dir / "predictive_models.json") or {}
    within_bin = _load_json(run_dir / "within_bin.json") or {}
    decode = _load_json(run_dir / "decode_ablation.json") or {}

    missing_artifacts = [name for name in required_artifacts if not (run_dir / name).exists()]
    dataset_cfg = cfg.get("dataset", {}) or collect.get("dataset", {}) or {}
    model_path = str(cfg.get("model", {}).get("model_path") or collect.get("model_path") or "unknown")
    regime = _infer_regime(cfg, run_dir.name)
    scalar_name, scalar_delta_mean = _collect_scalar_summary(within_bin)
    predictive_eval = predictive.get("evaluation", {}) if isinstance(predictive, dict) else {}
    decode_cfg = cfg.get("decode", {}) if isinstance(cfg, dict) else {}
    predictive_bootstrap = predictive.get("bootstrap", {}) if isinstance(predictive, dict) else {}

    accuracies = decode.get("accuracy", {}) if isinstance(decode, dict) else {}
    avg_calls = decode.get("avg_calls_per_sample", {}) if isinstance(decode, dict) else {}
    decode_efficiency = decode.get("efficiency", {}) if isinstance(decode, dict) else {}
    scalar_decode_keys = sorted(k for k in accuracies if str(k).startswith("trigger_sc_scalar_"))
    best_scalar_key = None
    best_scalar_acc = None
    if scalar_decode_keys:
        best_scalar_key = max(scalar_decode_keys, key=lambda key: float(accuracies.get(key, float("-inf"))))
        best_scalar_acc = float(accuracies[best_scalar_key])
    primary_trigger_vs_scalar = (
        None
        if best_scalar_acc is None or accuracies.get("trigger_sc") is None
        else float(accuracies["trigger_sc"] - best_scalar_acc)
    )
    frontier_trigger_vs_scalar = decode_efficiency.get("frontier_gain_over_best_scalar")
    matched_budget_trigger_vs_scalar = decode_efficiency.get("trigger_sc_gain_over_best_scalar_matched_budget")
    chosen_trigger_vs_scalar = frontier_trigger_vs_scalar
    comparison_source = "frontier"
    if chosen_trigger_vs_scalar is None:
        chosen_trigger_vs_scalar = matched_budget_trigger_vs_scalar
        comparison_source = "matched_budget"
    if chosen_trigger_vs_scalar is None:
        chosen_trigger_vs_scalar = primary_trigger_vs_scalar
        comparison_source = "primary_threshold"

    return {
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "artifacts_complete": len(missing_artifacts) == 0,
        "missing_artifacts": missing_artifacts,
        "seed": cfg.get("seed"),
        "regime": regime,
        "model_path": model_path,
        "model_slug": _normalize_slug(model_path.split("/")[-1]),
        "dataset_name": dataset_cfg.get("name"),
        "dataset_config": dataset_cfg.get("config"),
        "dataset_split": dataset_cfg.get("split"),
        "dataset_id": _dataset_id(dataset_cfg),
        "dataset_limit": dataset_cfg.get("limit"),
        "collect_accuracy": collect.get("accuracy"),
        "collect_n_records": collect.get("n_records"),
        "predictive_auc_gain": predictive.get("improvement", {}).get("auc_gain"),
        "predictive_accuracy_gain": predictive.get("improvement", {}).get("accuracy_gain"),
        "predictive_auc_gain_lower95": (
            predictive.get("improvement_lower_bounds", {}).get("auc_gain")
            or predictive_bootstrap.get("auc_gain", {}).get("lower")
        ),
        "predictive_accuracy_gain_lower95": (
            predictive.get("improvement_lower_bounds", {}).get("accuracy_gain")
            or predictive_bootstrap.get("accuracy_gain", {}).get("lower")
        ),
        "predictive_ece_gain": predictive.get("improvement", {}).get("ece_gain"),
        "predictive_log_loss_gain": predictive.get("improvement", {}).get("log_loss_gain"),
        "predictive_auc_ms": predictive.get("M_s", {}).get("auc"),
        "predictive_auc_ms_plus_pi": predictive.get("M_s_plus_pi", {}).get("auc"),
        "predictive_repeated_splits": predictive_eval.get("repeated_splits"),
        "predictive_threshold_strategy": predictive_eval.get("threshold_strategy"),
        "decode_eval_limit": decode_cfg.get("eval_limit"),
        "within_bin_best_scalar": scalar_name,
        "within_bin_best_delta_acc_mean": scalar_delta_mean,
        "decode_baseline_acc": accuracies.get("baseline_single"),
        "decode_always_sc_acc": accuracies.get("always_sc"),
        "decode_trigger_sc_acc": accuracies.get("trigger_sc"),
        "decode_temp_steer_acc": accuracies.get("temp_steer"),
        "decode_best_scalar_name": best_scalar_key,
        "decode_best_scalar_acc": best_scalar_acc,
        "decode_trigger_vs_best_scalar": chosen_trigger_vs_scalar,
        "decode_primary_trigger_vs_best_scalar": primary_trigger_vs_scalar,
        "decode_matched_budget_trigger_vs_best_scalar": matched_budget_trigger_vs_scalar,
        "decode_frontier_gain_over_best_scalar": frontier_trigger_vs_scalar,
        "decode_frontier_area_gain_over_best_scalar": decode_efficiency.get("frontier_area_gain_over_best_scalar"),
        "decode_frontier_positive_budget_fraction_over_best_scalar": decode_efficiency.get(
            "frontier_positive_budget_fraction_over_best_scalar"
        ),
        "decode_scalar_comparison_source": comparison_source,
        "decode_temp_vs_best_scalar": (
            None
            if best_scalar_acc is None or accuracies.get("temp_steer") is None
            else float(accuracies["temp_steer"] - best_scalar_acc)
        ),
        "decode_trigger_gain_over_baseline": decode.get("efficiency", {}).get("trigger_sc_gain_over_baseline"),
        "decode_temp_gain_over_baseline": decode.get("efficiency", {}).get("temp_steer_gain_over_baseline"),
        "decode_best_scalar_gain_over_baseline": (
            None
            if best_scalar_acc is None or accuracies.get("baseline_single") is None
            else float(best_scalar_acc - float(accuracies["baseline_single"]))
        ),
        "decode_trigger_avg_calls": avg_calls.get("trigger_sc"),
        "decode_always_avg_calls": avg_calls.get("always_sc"),
        "decode_temp_avg_calls": avg_calls.get("temp_steer"),
        "decode_trigger_rate": decode.get("trigger_rates", {}).get("provenance", decode.get("trigger_rate")),
        "decode_scalar_trigger_rate": (
            None
            if not best_scalar_key
            else decode.get("trigger_rates", {}).get(best_scalar_key.removeprefix("trigger_sc_"))
        ),
    }


def _expected_matrix(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    matrix = protocol.get("matrix", {})
    regimes = matrix.get("regimes", {})
    regime_specs = {
        regime_name: _resolve_regime_spec(regime_name, regime_spec)
        for regime_name, regime_spec in regimes.items()
    }
    seeds = list(matrix.get("seeds", []))
    models = list(matrix.get("models", []))
    datasets = list(matrix.get("datasets", []))
    expected = []
    regime_cfg_cache = {
        regime_name: load_yaml(_repo_root() / regime_spec["config_path"])
        for regime_name, regime_spec in regime_specs.items()
    }
    for regime_name, regime_spec in regime_specs.items():
        regime_cfg = regime_cfg_cache.get(regime_name, {}) or {}
        base_dataset = regime_cfg.get("dataset", {}) if isinstance(regime_cfg, dict) else {}
        base_decode = regime_cfg.get("decode", {}) if isinstance(regime_cfg, dict) else {}
        regime_datasets = [dataset for dataset in datasets if _dataset_matches(dataset, regime_spec["datasets"])]
        for seed in seeds:
            for model_path in models:
                for dataset in regime_datasets:
                    expected.append(
                        {
                            "regime": regime_name,
                            "seed": seed,
                            "model_path": model_path,
                            "dataset_id": _dataset_id(dataset),
                            "dataset_limit": dataset.get("limit", base_dataset.get("limit")),
                            "decode_eval_limit": base_decode.get("eval_limit"),
                        }
                    )
    return expected


def _expected_keys(protocol: dict[str, Any]) -> set[tuple[Any, ...]]:
    return {_match_key(item) for item in _expected_matrix(protocol)}


def _match_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("regime"),
        row.get("seed"),
        row.get("model_path"),
        row.get("dataset_id"),
        row.get("dataset_limit"),
        row.get("decode_eval_limit"),
    )


def _scope_rows(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> list[dict[str, Any]]:
    expected_keys = _expected_keys(protocol)
    if not expected_keys:
        return list(rows)
    matched_rows = [row for row in rows if _match_key(row) in expected_keys]
    by_key: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in matched_rows:
        by_key.setdefault(_match_key(row), []).append(row)

    def _row_quality(row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            int(bool(row.get("artifacts_complete"))),
            int(row.get("decode_best_scalar_name") is not None),
            int(row.get("decode_trigger_vs_best_scalar") is not None),
            int(row.get("decode_trigger_gain_over_baseline") is not None),
            int(row.get("within_bin_best_delta_acc_mean") is not None),
            int(row.get("predictive_auc_gain") is not None),
            int(str(row.get("run_name", "")).startswith("proof_")),
            str(row.get("run_name", "")),
        )

    scoped_rows = [max(candidates, key=_row_quality) for candidates in by_key.values()]
    return sorted(scoped_rows, key=lambda row: str(row.get("run_name", "")))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_checklist(rows: list[dict[str, Any]], protocol: dict[str, Any]) -> dict[str, Any]:
    req = protocol.get("requirements", {})
    predictive_req = req.get("predictive", {})
    within_req = req.get("within_bin", {})
    decode_req = req.get("decode", {})
    robust_req = req.get("robustness", {})

    complete_rows = [row for row in rows if row["artifacts_complete"]]
    expected = _expected_matrix(protocol)
    complete_keys = {_match_key(row) for row in complete_rows}
    missing_expected = [item for item in expected if _match_key(item) not in complete_keys]

    required_scalar_baselines = list(decode_req.get("required_scalar_baselines", []))
    required_regimes = list((protocol.get("matrix", {}).get("regimes", {}) or {}).keys())
    regime_rows = {
        regime: [row for row in complete_rows if row.get("regime") == regime]
        for regime in required_regimes
    }
    covered_regimes = [regime for regime, runs in regime_rows.items() if runs]

    predictive_runs = [
        row
        for row in complete_rows
        if row.get("predictive_auc_gain") is not None and row.get("predictive_accuracy_gain") is not None
    ]
    min_auc_gain = float(predictive_req.get("min_auc_gain", 0.0))
    min_accuracy_gain = float(predictive_req.get("min_accuracy_gain", 0.0))
    min_auc_gain_lower = predictive_req.get("min_auc_gain_lower_bound")
    min_accuracy_gain_lower = predictive_req.get("min_accuracy_gain_lower_bound")
    min_pass_fraction = float(predictive_req.get("min_pass_fraction", 1.0))
    max_negative_auc_gain = predictive_req.get("max_negative_auc_gain")
    max_negative_accuracy_gain = predictive_req.get("max_negative_accuracy_gain")

    predictive_results = []
    for row in predictive_runs:
        auc_gain = float(row["predictive_auc_gain"])
        accuracy_gain = float(row["predictive_accuracy_gain"])
        auc_gain_lower = row.get("predictive_auc_gain_lower95")
        accuracy_gain_lower = row.get("predictive_accuracy_gain_lower95")
        thresholds_pass = auc_gain >= min_auc_gain and accuracy_gain >= min_accuracy_gain
        if min_auc_gain_lower is not None:
            thresholds_pass = thresholds_pass and auc_gain_lower is not None and float(auc_gain_lower) >= float(min_auc_gain_lower)
        if min_accuracy_gain_lower is not None:
            thresholds_pass = (
                thresholds_pass
                and accuracy_gain_lower is not None
                and float(accuracy_gain_lower) >= float(min_accuracy_gain_lower)
            )
        floor_pass = True
        if max_negative_auc_gain is not None:
            floor_pass = floor_pass and auc_gain >= float(max_negative_auc_gain)
        if max_negative_accuracy_gain is not None:
            floor_pass = floor_pass and accuracy_gain >= float(max_negative_accuracy_gain)
        predictive_results.append(
            {
                "run_name": row["run_name"],
                "auc_gain": auc_gain,
                "accuracy_gain": accuracy_gain,
                "auc_gain_lower95": auc_gain_lower,
                "accuracy_gain_lower95": accuracy_gain_lower,
                "pass_thresholds": thresholds_pass,
                "pass_floor": floor_pass,
            }
        )

    predictive_pass_fraction = (
        float(sum(1 for item in predictive_results if item["pass_thresholds"])) / float(len(predictive_results))
        if predictive_results
        else 0.0
    )
    predictive_floor_pass = all(item["pass_floor"] for item in predictive_results) if predictive_results else False
    predictive_pass = bool(predictive_results) and predictive_pass_fraction >= min_pass_fraction and predictive_floor_pass

    within_bin_runs = [row for row in complete_rows if row.get("within_bin_best_delta_acc_mean") is not None]
    within_bin_pass = bool(within_bin_runs) and all(
        float(row["within_bin_best_delta_acc_mean"]) >= float(within_req.get("min_delta_acc_mean", 0.0))
        for row in within_bin_runs
    )

    decode_rows = [
        row
        for row in complete_rows
        if row.get("decode_trigger_gain_over_baseline") is not None
        and row.get("decode_always_avg_calls") is not None
        and row.get("decode_trigger_avg_calls") is not None
    ]
    decode_baseline_pass = bool(decode_rows) and all(
        float(row["decode_trigger_gain_over_baseline"]) >= float(decode_req.get("min_gain_over_baseline", 0.0))
        and float(row["decode_trigger_avg_calls"]) / max(1e-8, float(row["decode_always_avg_calls"]))
        <= float(decode_req.get("max_avg_calls_ratio_vs_always_sc", 1.0))
        for row in decode_rows
    )

    scalar_baseline_present = bool(decode_rows) and all(
        row.get("decode_best_scalar_name") in required_scalar_baselines or row.get("decode_best_scalar_name") is not None
        for row in decode_rows
    )
    decode_scalar_pass = scalar_baseline_present and all(
        row.get("decode_trigger_vs_best_scalar") is not None
        and float(row["decode_trigger_vs_best_scalar"]) >= float(decode_req.get("min_gain_over_best_scalar", 0.0))
        for row in decode_rows
    )

    seeds_by_regime = {
        regime: sorted({row.get("seed") for row in runs if row.get("seed") is not None})
        for regime, runs in regime_rows.items()
    }
    min_seeds = int(robust_req.get("min_seeds_per_regime", 1))
    seed_pass = bool(required_regimes) and all(len(seeds_by_regime.get(regime, [])) >= min_seeds for regime in required_regimes)

    model_count = len({row.get("model_path") for row in complete_rows if row.get("model_path")})
    dataset_count = len({row.get("dataset_id") for row in complete_rows if row.get("dataset_id")})
    model_pass = model_count >= int(robust_req.get("min_models", 1))
    dataset_pass = dataset_count >= int(robust_req.get("min_datasets", 1))

    if (
        predictive_pass
        and within_bin_pass
        and decode_baseline_pass
        and decode_scalar_pass
        and seed_pass
        and model_pass
        and dataset_pass
        and len(missing_expected) == 0
    ):
        overall_status = "proof_ready"
    elif predictive_pass and within_bin_pass and decode_baseline_pass:
        overall_status = "strong_support_not_proven"
    else:
        overall_status = "insufficient"

    next_experiments = []
    if not predictive_pass:
        failing_predictive = [item["run_name"] for item in predictive_results if not item["pass_thresholds"]]
        failing_floor = [item["run_name"] for item in predictive_results if not item["pass_floor"]]
        next_experiments.append(
            {
                "type": "predictive_gap",
                "message": (
                    "Predictive uplift is not broad enough yet. "
                    + f"pass_fraction={predictive_pass_fraction:.2f} (target {min_pass_fraction:.2f})."
                ),
                "failing_runs": failing_predictive[:8],
                "floor_failures": failing_floor[:8],
            }
        )
    if missing_expected:
        next_experiments.append(
            {
                "type": "matrix_coverage",
                "message": f"Complete the planned GSM8K replication matrix: {len(missing_expected)} run(s) missing.",
                "missing": missing_expected[:12],
            }
        )
    if not scalar_baseline_present:
        next_experiments.append(
            {
                "type": "decode_baseline",
                "message": "Re-run decode ablations with scalar-only triggers so provenance is compared against matched-compute scalar baselines.",
                "required_baselines": required_scalar_baselines,
            }
        )
    elif not decode_scalar_pass:
        next_experiments.append(
            {
                "type": "decode_gap",
                "message": "Provenance trigger is not consistently beating the best scalar trigger yet. Tune thresholding or basis learning before claiming novelty.",
            }
        )
    if not seed_pass:
        next_experiments.append(
            {
                "type": "seed_replication",
                "message": f"Run at least {min_seeds} seeds per regime.",
                "current": seeds_by_regime,
            }
        )
    if not model_pass:
        next_experiments.append(
            {
                "type": "cross_model",
                "message": f"Replicate on at least {int(robust_req.get('min_models', 1))} model families.",
                "suggested_models": protocol.get("suggested_extensions", {}).get("models", []),
            }
        )
    if not dataset_pass:
        next_experiments.append(
            {
                "type": "cross_dataset",
                "message": f"Replicate on at least {int(robust_req.get('min_datasets', 1))} numeric reasoning datasets.",
                "suggested_datasets": protocol.get("suggested_extensions", {}).get("datasets", []),
            }
        )

    return {
        "overall_status": overall_status,
        "complete_runs": len(complete_rows),
        "covered_regimes": covered_regimes,
        "missing_expected_runs": missing_expected,
        "summary": {
            "mean_predictive_auc_gain": _safe_mean([row.get("predictive_auc_gain") for row in predictive_runs]),
            "mean_predictive_accuracy_gain": _safe_mean([row.get("predictive_accuracy_gain") for row in predictive_runs]),
            "predictive_pass_fraction": predictive_pass_fraction,
            "mean_within_bin_delta_acc": _safe_mean([row.get("within_bin_best_delta_acc_mean") for row in within_bin_runs]),
            "mean_decode_trigger_gain_over_baseline": _safe_mean(
                [row.get("decode_trigger_gain_over_baseline") for row in decode_rows]
            ),
            "mean_decode_trigger_vs_best_scalar": _safe_mean(
                [row.get("decode_trigger_vs_best_scalar") for row in decode_rows]
            ),
            "distinct_models": model_count,
            "distinct_datasets": dataset_count,
        },
        "checks": [
            {
                "name": "predictive_gain_beyond_scalars",
                "pass": predictive_pass,
                "details": {
                    "min_auc_gain": min_auc_gain,
                    "min_accuracy_gain": min_accuracy_gain,
                    "min_auc_gain_lower_bound": min_auc_gain_lower,
                    "min_accuracy_gain_lower_bound": min_accuracy_gain_lower,
                    "min_pass_fraction": min_pass_fraction,
                    "current_pass_fraction": predictive_pass_fraction,
                    "max_negative_auc_gain": max_negative_auc_gain,
                    "max_negative_accuracy_gain": max_negative_accuracy_gain,
                    "failing_runs": [item["run_name"] for item in predictive_results if not item["pass_thresholds"]],
                },
            },
            {
                "name": "within_bin_separation",
                "pass": within_bin_pass,
                "details": {"min_delta_acc_mean": within_req.get("min_delta_acc_mean")},
            },
            {
                "name": "decode_gain_over_baseline",
                "pass": decode_baseline_pass,
                "details": {
                    "min_gain_over_baseline": decode_req.get("min_gain_over_baseline"),
                    "max_avg_calls_ratio_vs_always_sc": decode_req.get("max_avg_calls_ratio_vs_always_sc"),
                },
            },
            {
                "name": "decode_gain_over_scalar_baseline",
                "pass": decode_scalar_pass,
                "details": {
                    "required_scalar_baselines": required_scalar_baselines,
                    "min_gain_over_best_scalar": decode_req.get("min_gain_over_best_scalar"),
                },
            },
            {
                "name": "seed_replication",
                "pass": seed_pass,
                "details": {
                    "min_seeds_per_regime": min_seeds,
                    "current": seeds_by_regime,
                },
            },
            {
                "name": "cross_model_replication",
                "pass": model_pass,
                "details": {
                    "min_models": robust_req.get("min_models"),
                    "current": model_count,
                },
            },
            {
                "name": "cross_dataset_replication",
                "pass": dataset_pass,
                "details": {
                    "min_datasets": robust_req.get("min_datasets"),
                    "current": dataset_count,
                },
            },
        ],
        "next_experiments": next_experiments,
    }


def _write_markdown(path: Path, checklist: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Proof Status",
        "",
        f"- overall_status: `{checklist['overall_status']}`",
        f"- complete_runs: `{checklist['complete_runs']}`",
        f"- covered_regimes: `{', '.join(checklist.get('covered_regimes', [])) or 'none'}`",
    ]
    ignored_complete_runs = list(checklist.get("ignored_complete_runs", []))
    if ignored_complete_runs:
        lines.append(f"- ignored_complete_runs: `{len(ignored_complete_runs)}` (outside protocol scope)")

    lines.extend([
        "",
        "## Checklist",
        "",
    ])
    for item in checklist.get("checks", []):
        status = "PASS" if item.get("pass") else "FAIL"
        lines.append(f"- {status} `{item['name']}`: {json.dumps(item.get('details', {}), ensure_ascii=False)}")

    lines.extend(["", "## Next Experiments", ""])
    if checklist.get("next_experiments"):
        for item in checklist["next_experiments"]:
            lines.append(f"- {item['type']}: {item['message']}")
    else:
        lines.append("- none")

    lines.extend(["", "## Complete Runs", ""])
    for row in rows:
        if not row["artifacts_complete"]:
            continue
        lines.append(
            "- "
            + f"{row['run_name']}: regime={row['regime']}, seed={row['seed']}, "
            + f"auc_gain={row['predictive_auc_gain']}, acc_gain={row['predictive_accuracy_gain']}, "
            + f"predictive_repeats={row['predictive_repeated_splits']}, trigger_gain={row['decode_trigger_gain_over_baseline']}, "
            + f"trigger_vs_best_scalar={row['decode_trigger_vs_best_scalar']}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_proof_report(runs_root: Path, output_dir: Path, protocol_path: Path) -> dict[str, Any]:
    protocol = load_yaml(protocol_path)
    required_artifacts = list(protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", []))

    rows = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        rows.append(_extract_run_row(run_dir, required_artifacts))

    scoped_rows = _scope_rows(rows, protocol)
    scoped_keys = {_match_key(row) for row in scoped_rows}
    ignored_complete_runs = [
        row["run_name"]
        for row in rows
        if row["artifacts_complete"] and scoped_keys and _match_key(row) not in scoped_keys
    ]

    checklist = _build_checklist(scoped_rows, protocol)
    checklist["ignored_complete_runs"] = ignored_complete_runs

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "proof_run_index.csv", rows)
    _write_csv(output_dir / "proof_run_index_scoped.csv", scoped_rows)
    save_json(output_dir / "proof_claim_checklist.json", checklist)
    _write_markdown(output_dir / "proof_status.md", checklist, scoped_rows)
    return checklist


def parse_args() -> argparse.Namespace:
    repo_root = _repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-root",
        default=str(repo_root / "provenance_gsm8k" / "outputs" / "runs"),
    )
    ap.add_argument(
        "--output-dir",
        default=str(repo_root / "results" / "proof"),
    )
    ap.add_argument(
        "--protocol",
        default=str(repo_root / "provenance_gsm8k" / "configs" / "proof_protocol.yaml"),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    checklist = build_proof_report(
        runs_root=Path(args.runs_root),
        output_dir=Path(args.output_dir),
        protocol_path=Path(args.protocol),
    )
    print(f"[proof] status={checklist['overall_status']}")
    print(f"[proof] report={Path(args.output_dir) / 'proof_status.md'}")


if __name__ == "__main__":
    main()
