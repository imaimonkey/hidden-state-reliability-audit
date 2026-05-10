from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score

from provenance_gsm8k.src.analysis.router_models import (
    DEFAULT_SCALAR_KEYS,
    build_router_feature_families,
    build_scalar_stratified_folds,
    fit_router_model,
    safe_auc,
    score_router_model,
)
from provenance_gsm8k.src.utils.io import save_json, save_jsonl
from provenance_gsm8k.src.utils.metrics import numeric_equal


def _sorted_unique_budgets(values: list[int] | tuple[int, ...]) -> list[int]:
    budgets = sorted({max(1, int(v)) for v in values})
    return budgets or [1, 3, 5, 7]


def _majority_answer(preds: list[str]) -> str:
    counts: dict[str, int] = {}
    for pred in preds:
        key = str(pred)
        counts[key] = counts.get(key, 0) + 1
    return max(sorted(counts), key=lambda key: counts[key]) if counts else "NULL"


def _best_accuracy_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yp = np.asarray(y_prob, dtype=np.float64)
    if yp.size == 0:
        return 0.5
    candidates = np.unique(np.concatenate([[0.0, 0.5, 1.0], np.round(yp, 8)]))
    labels = np.asarray(y_true, dtype=np.int64)
    best_threshold = 0.5
    best_accuracy = -1.0
    for threshold in candidates:
        acc = float(accuracy_score(labels, (yp >= float(threshold)).astype(int)))
        if acc > best_accuracy + 1e-12 or (
            abs(acc - best_accuracy) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
        ):
            best_threshold = float(threshold)
            best_accuracy = acc
    return float(best_threshold)


def _cross_fit_utility_family(
    x: np.ndarray,
    y: np.ndarray,
    *,
    scalar_values: np.ndarray,
    n_folds: int,
    n_bins: int,
    seed: int,
    threshold_quantiles: list[float],
) -> dict[str, Any]:
    labels = np.asarray(y, dtype=np.int64)
    if labels.size == 0:
        return {
            "utility_score": np.asarray([], dtype=np.float32),
            "utility_prob": np.asarray([], dtype=np.float32),
            "thresholds": {f"{float(q):.2f}": np.asarray([], dtype=np.float32) for q in threshold_quantiles},
            "folds": [],
            "summary": {
                "crossfit_auc_positive_utility": None,
                "crossfit_accuracy_positive_utility": 0.0,
                "accuracy_threshold": 0.5,
                "positive_utility_rate": 0.0,
                "n_samples": 0,
            },
        }
    fold_ids, split_meta = build_scalar_stratified_folds(
        scalar_values=scalar_values,
        y=labels,
        n_folds=n_folds,
        n_bins=n_bins,
        seed=seed,
    )

    threshold_quantiles = sorted({float(q) for q in threshold_quantiles})
    utility_scores = np.full((len(labels),), np.nan, dtype=np.float32)
    utility_prob = np.full((len(labels),), np.nan, dtype=np.float32)
    calibrated_thresholds = {
        f"{q:.2f}": np.full((len(labels),), np.nan, dtype=np.float32)
        for q in threshold_quantiles
    }
    fold_rows = []

    for assignment in split_meta["assignments"]:
        eval_fold = int(assignment["eval_fold"])
        calibration_fold = int(assignment["calibration_fold"])
        eval_idx = np.where(fold_ids == eval_fold)[0]
        calib_idx = np.where(fold_ids == calibration_fold)[0]
        train_idx = np.where(
            np.isin(fold_ids, np.asarray(assignment["train_folds"], dtype=np.int64))
        )[0]
        model = fit_router_model(np.asarray(x)[train_idx], labels[train_idx], seed=seed + eval_fold)
        calib_logits, calib_prob = score_router_model(model, np.asarray(x)[calib_idx])
        eval_logits, eval_prob = score_router_model(model, np.asarray(x)[eval_idx])
        utility_scores[eval_idx] = eval_logits
        utility_prob[eval_idx] = eval_prob

        threshold_map = {}
        for q in threshold_quantiles:
            threshold = float(np.quantile(calib_logits, q)) if calib_logits.size else 0.0
            calibrated_thresholds[f"{q:.2f}"][eval_idx] = threshold
            threshold_map[f"{q:.2f}"] = threshold

        train_logits, train_prob = score_router_model(model, np.asarray(x)[train_idx])
        fold_rows.append(
            {
                "eval_fold": eval_fold,
                "calibration_fold": calibration_fold,
                "n_train": int(train_idx.size),
                "n_calibration": int(calib_idx.size),
                "n_eval": int(eval_idx.size),
                "model_mode": str(model["mode"]),
                "train_accuracy": float(accuracy_score(labels[train_idx], (train_prob >= 0.5).astype(int))),
                "calibration_accuracy": float(accuracy_score(labels[calib_idx], (calib_prob >= 0.5).astype(int))),
                "eval_accuracy": float(accuracy_score(labels[eval_idx], (eval_prob >= 0.5).astype(int))),
                "train_auc": safe_auc(labels[train_idx], train_logits),
                "calibration_auc": safe_auc(labels[calib_idx], calib_logits),
                "eval_auc": safe_auc(labels[eval_idx], eval_logits),
                "thresholds": threshold_map,
            }
        )

    fill = float(np.nanmean(utility_prob)) if np.any(np.isfinite(utility_prob)) else 0.5
    threshold = _best_accuracy_threshold(labels, np.nan_to_num(utility_prob, nan=fill))
    overall_accuracy = float(accuracy_score(labels, (utility_prob >= threshold).astype(int)))
    return {
        "utility_score": utility_scores.astype(np.float32),
        "utility_prob": utility_prob.astype(np.float32),
        "thresholds": calibrated_thresholds,
        "folds": fold_rows,
        "summary": {
            "crossfit_auc_positive_utility": safe_auc(labels, utility_scores),
            "crossfit_accuracy_positive_utility": overall_accuracy,
            "accuracy_threshold": float(threshold),
            "positive_utility_rate": float(np.mean(labels)) if len(labels) else 0.0,
            "n_samples": int(len(labels)),
        },
    }


def _evaluate_policy_rows(
    trace_rows: list[dict[str, Any]],
    utility_labels: np.ndarray,
    negative_labels: np.ndarray,
    budget_key: str,
    trigger_flags: list[bool],
) -> dict[str, Any]:
    if not trace_rows:
        return {
            "accuracy": 0.0,
            "avg_calls_per_sample": 0.0,
            "trigger_rate": 0.0,
            "gain_over_baseline": 0.0,
            "gain_over_always": 0.0,
            "rescue_precision": 0.0,
            "rescue_recall": 0.0,
            "trigger_harm_rate": 0.0,
            "n_triggered": 0,
        }

    budget = int(budget_key)
    final_correct = []
    baseline_correct = []
    always_correct = []
    triggered_positive = 0
    triggered_negative = 0
    n_triggered = 0
    for idx, row in enumerate(trace_rows):
        primary = (row.get("budgets", {}) or {}).get(budget_key, {})
        base_correct = bool(row.get("baseline_correct"))
        triggered = bool(trigger_flags[idx]) if idx < len(trigger_flags) else False
        current_correct = bool(primary.get("correct")) if triggered else base_correct
        final_correct.append(1.0 if current_correct else 0.0)
        baseline_correct.append(1.0 if base_correct else 0.0)
        always_correct.append(1.0 if bool(primary.get("correct")) else 0.0)
        if triggered:
            n_triggered += 1
            if int(utility_labels[idx]) == 1:
                triggered_positive += 1
            if int(negative_labels[idx]) == 1:
                triggered_negative += 1

    total_positive = int(np.sum(utility_labels))
    accuracy = float(np.mean(final_correct))
    baseline_accuracy = float(np.mean(baseline_correct))
    always_accuracy = float(np.mean(always_correct))
    trigger_rate = float(n_triggered / max(1, len(trace_rows)))
    avg_calls = float(1.0 + trigger_rate * max(0, budget - 1))
    return {
        "accuracy": accuracy,
        "avg_calls_per_sample": avg_calls,
        "trigger_rate": trigger_rate,
        "gain_over_baseline": float(accuracy - baseline_accuracy),
        "gain_over_always": float(accuracy - always_accuracy),
        "rescue_precision": float(triggered_positive / max(1, n_triggered)),
        "rescue_recall": float(triggered_positive / max(1, total_positive)),
        "trigger_harm_rate": float(triggered_negative / max(1, n_triggered)),
        "n_triggered": int(n_triggered),
    }


def _best_policy_row(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(
        rows,
        key=lambda row: (
            float(row.get("accuracy", 0.0)),
            -float(row.get("avg_calls_per_sample", float("inf"))),
            -float(row.get("threshold_quantile", 0.0)),
        ),
    )


def run_compute_value_analysis(
    basis: dict[str, Any],
    raw_payload: dict[str, Any],
    router_payload: dict[str, Any],
    cfg: dict[str, Any],
    run_dir: Path,
    *,
    trace_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    compute_cfg = cfg.get("compute_value", {}) or {}
    budgets = _sorted_unique_budgets(list(compute_cfg.get("budgets", [1, 3, 5, 7])))
    primary_budget = int(compute_cfg.get("primary_budget", max(budgets)))
    if primary_budget not in budgets:
        budgets.append(primary_budget)
        budgets = sorted(budgets)
    budget_keys = [str(int(v)) for v in budgets]
    threshold_quantiles = list(
        compute_cfg.get(
            "threshold_quantiles",
            cfg.get("decode", {}).get("budget_quantiles", [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]),
        )
    )
    scalar_keys = list(
        compute_cfg.get(
            "scalar_keys",
            cfg.get("decode", {}).get(
                "scalar_keys",
                cfg.get("predictive", {}).get("scalar_keys", DEFAULT_SCALAR_KEYS),
            ),
        )
    )
    max_calls_ratio_vs_always = float(compute_cfg.get("max_calls_ratio_vs_always", 1.0))
    n_folds = max(3, int(compute_cfg.get("crossfit_folds", cfg.get("decode", {}).get("crossfit_folds", 4))))
    n_bins = int(compute_cfg.get("crossfit_split_bins", cfg.get("decode", {}).get("crossfit_split_bins", 20)))
    scalar_split_key = scalar_keys[0] if scalar_keys else "s1_margin_final"
    scalar_values = np.asarray((basis.get("scalars", {}) or {}).get(scalar_split_key, []), dtype=np.float32)
    if scalar_values.size == 0:
        scalar_values = np.asarray((basis.get("scalars", {}) or {}).get("s1_margin_final", []), dtype=np.float32)

    sample_ids = [int(sample_id) for sample_id in basis.get("sample_ids", [])]
    trace_by_id = {int(row["sample_id"]): row for row in trace_rows}
    record_by_id = {int(rec["sample_id"]): rec for rec in raw_payload.get("records", [])}
    ordered_trace_rows = []
    for sample_id in sample_ids:
        trace = dict(trace_by_id.get(sample_id, {}))
        if not trace:
            continue
        record = record_by_id.get(sample_id, {})
        sampled_preds = [str(pred) for pred in list(trace.get("sampled_preds", []) or [])]
        base_pred = str(trace.get("baseline_pred", "NULL"))
        gold_answer = str(trace.get("gold_answer", record.get("gold_answer", "NULL")))
        verifier_name = str(record.get("verifier_name") or cfg.get("dataset", {}).get("name") or "")
        dataset_name = str(record.get("dataset_name") or cfg.get("dataset", {}).get("name") or "")
        baseline_correct = bool(trace.get("baseline_correct"))
        budget_rows = {}
        positive_any = False
        negative_any = False
        for budget in budgets:
            effective_budget = min(int(budget), 1 + len(sampled_preds))
            preds = [base_pred] + sampled_preds[: max(0, effective_budget - 1)]
            majority_pred = _majority_answer(preds)
            correct = bool(
                numeric_equal(
                    majority_pred,
                    gold_answer,
                    verifier=verifier_name,
                    dataset_name=dataset_name,
                )
            )
            delta = int(correct) - int(baseline_correct)
            positive_any = positive_any or delta > 0
            negative_any = negative_any or delta < 0
            budget_rows[str(int(budget))] = {
                "budget": int(budget),
                "effective_budget": int(effective_budget),
                "pred": majority_pred,
                "correct": bool(correct),
                "delta": int(delta),
                "improved": bool(delta > 0),
                "degraded": bool(delta < 0),
            }
        ordered_trace_rows.append(
            {
                "sample_id": sample_id,
                "question": record.get("question"),
                "error_type": record.get("error_type", trace.get("error_type")),
                "dataset_name": dataset_name,
                "verifier_name": verifier_name,
                "gold_answer": gold_answer,
                "baseline_pred": base_pred,
                "baseline_correct": baseline_correct,
                "sampled_preds": sampled_preds,
                "positive_utility_any": bool(positive_any),
                "negative_utility_any": bool(negative_any),
                "budgets": budget_rows,
            }
        )

    save_jsonl(run_dir / "compute_value_trace.jsonl", ordered_trace_rows)

    baseline_accuracy = float(np.mean([1.0 if row["baseline_correct"] else 0.0 for row in ordered_trace_rows])) if ordered_trace_rows else 0.0
    families = build_router_feature_families(basis, raw_payload, scalar_keys=scalar_keys)
    family_names = [name for name in ("scalar_only", "scalar_plus_provenance", "hidden_probe") if name in families]
    budget_results: dict[str, Any] = {}
    frontier_rows: list[dict[str, Any]] = []
    seed = int(cfg.get("seed", 42)) + 701

    for budget_key in budget_keys:
        utility_labels = np.asarray(
            [1 if (row.get("budgets", {}) or {}).get(budget_key, {}).get("improved") else 0 for row in ordered_trace_rows],
            dtype=np.int64,
        )
        negative_labels = np.asarray(
            [1 if (row.get("budgets", {}) or {}).get(budget_key, {}).get("degraded") else 0 for row in ordered_trace_rows],
            dtype=np.int64,
        )
        always_accuracy = float(
            np.mean([1.0 if (row.get("budgets", {}) or {}).get(budget_key, {}).get("correct") else 0.0 for row in ordered_trace_rows])
        ) if ordered_trace_rows else 0.0
        families_payload = {}
        for family_name in family_names:
            family = families[family_name]
            payload = _cross_fit_utility_family(
                x=np.asarray(family["X"], dtype=np.float32),
                y=utility_labels,
                scalar_values=scalar_values,
                n_folds=n_folds,
                n_bins=n_bins,
                seed=seed,
                threshold_quantiles=[float(q) for q in threshold_quantiles],
            )
            threshold_rows = []
            for q in threshold_quantiles:
                q_key = f"{float(q):.2f}"
                thresholds = np.asarray(payload["thresholds"][q_key], dtype=np.float32)
                scores = np.asarray(payload["utility_score"], dtype=np.float32)
                flags = [bool(score >= threshold) for score, threshold in zip(scores, thresholds)]
                policy = _evaluate_policy_rows(
                    ordered_trace_rows,
                    utility_labels=utility_labels,
                    negative_labels=negative_labels,
                    budget_key=budget_key,
                    trigger_flags=flags,
                )
                row = {
                    "family": family_name,
                    "budget": int(budget_key),
                    "threshold_quantile": float(q),
                    **policy,
                }
                threshold_rows.append(row)
                frontier_rows.append(row)

            best_row = _best_policy_row(threshold_rows)
            always_calls = max(1, int(budget_key))
            eligible_rows = [
                row
                for row in threshold_rows
                if float(row.get("avg_calls_per_sample", float("inf"))) <= float(always_calls) * max_calls_ratio_vs_always + 1e-12
            ]
            eligible_best_row = _best_policy_row(eligible_rows)
            families_payload[family_name] = {
                "source": family["source"],
                "n_features": int(len(family["feature_names"])),
                "summary": payload["summary"],
                "best_policy_row": best_row,
                "eligible_best_policy_row": eligible_best_row,
                "threshold_rows": threshold_rows,
            }

        budget_results[budget_key] = {
            "budget": int(budget_key),
            "baseline_accuracy": baseline_accuracy,
            "always_accuracy": always_accuracy,
            "always_avg_calls_per_sample": float(int(budget_key)),
            "label_summary": {
                "n": int(len(utility_labels)),
                "positive_utility_count": int(np.sum(utility_labels)),
                "negative_utility_count": int(np.sum(negative_labels)),
                "positive_utility_rate": float(np.mean(utility_labels)) if len(utility_labels) else 0.0,
                "negative_utility_rate": float(np.mean(negative_labels)) if len(negative_labels) else 0.0,
            },
            "families": families_payload,
        }

    save_json(run_dir / "compute_value_frontier.json", {"rows": frontier_rows, "n_rows": int(len(frontier_rows))})

    primary = budget_results.get(str(primary_budget), {})
    primary_families = primary.get("families", {}) or {}
    scalar_family = (primary_families.get("scalar_only", {}) or {}).get("eligible_best_policy_row") or (
        primary_families.get("scalar_only", {}) or {}
    ).get("best_policy_row")
    provenance_family = (
        (primary_families.get("scalar_plus_provenance", {}) or {}).get("eligible_best_policy_row")
        or (primary_families.get("scalar_plus_provenance", {}) or {}).get("best_policy_row")
    )
    hidden_family = (
        (primary_families.get("hidden_probe", {}) or {}).get("eligible_best_policy_row")
        or (primary_families.get("hidden_probe", {}) or {}).get("best_policy_row")
    )
    scalar_summary = (primary_families.get("scalar_only", {}) or {}).get("summary", {})
    provenance_summary = (primary_families.get("scalar_plus_provenance", {}) or {}).get("summary", {})
    hidden_summary = (primary_families.get("hidden_probe", {}) or {}).get("summary", {})

    summary = {
        "run_name": run_dir.name,
        "dataset_name": cfg.get("dataset", {}).get("name"),
        "model_path": cfg.get("model", {}).get("model_path"),
        "seed": int(cfg.get("seed", 42)),
        "scalar_split_key": scalar_split_key,
        "budgets": [int(b) for b in budgets],
        "primary_budget": int(primary_budget),
        "max_calls_ratio_vs_always": max_calls_ratio_vs_always,
        "baseline_accuracy": baseline_accuracy,
        "budget_results": budget_results,
        "primary_budget_summary": {
            "budget": int(primary_budget),
            "predictive": {
                "scalar_only_auc_positive_utility": scalar_summary.get("crossfit_auc_positive_utility"),
                "provenance_auc_positive_utility": provenance_summary.get("crossfit_auc_positive_utility"),
                "hidden_probe_auc_positive_utility": hidden_summary.get("crossfit_auc_positive_utility"),
                "provenance_auc_gain_over_scalar": (
                    None
                    if provenance_summary.get("crossfit_auc_positive_utility") is None
                    or scalar_summary.get("crossfit_auc_positive_utility") is None
                    else float(
                        float(provenance_summary["crossfit_auc_positive_utility"])
                        - float(scalar_summary["crossfit_auc_positive_utility"])
                    )
                ),
            },
            "policy": {
                "baseline_accuracy": primary.get("baseline_accuracy"),
                "always_accuracy": primary.get("always_accuracy"),
                "always_avg_calls_per_sample": primary.get("always_avg_calls_per_sample"),
                "scalar_only_best_accuracy": None if not scalar_family else scalar_family.get("accuracy"),
                "provenance_best_accuracy": None if not provenance_family else provenance_family.get("accuracy"),
                "hidden_probe_best_accuracy": None if not hidden_family else hidden_family.get("accuracy"),
                "provenance_gain_over_baseline": None
                if not provenance_family
                else float(float(provenance_family["accuracy"]) - float(primary.get("baseline_accuracy", 0.0))),
                "provenance_gain_over_best_scalar": None
                if not provenance_family or not scalar_family
                else float(float(provenance_family["accuracy"]) - float(scalar_family["accuracy"])),
                "provenance_calls_ratio_vs_always": None
                if not provenance_family or float(primary.get("always_avg_calls_per_sample", 0.0)) <= 0.0
                else float(float(provenance_family["avg_calls_per_sample"]) / float(primary["always_avg_calls_per_sample"])),
                "best_scalar_family": "scalar_only" if scalar_family else None,
                "best_scalar_quantile": None if not scalar_family else scalar_family.get("threshold_quantile"),
                "provenance_best_quantile": None if not provenance_family else provenance_family.get("threshold_quantile"),
                "provenance_rescue_recall": None if not provenance_family else provenance_family.get("rescue_recall"),
                "provenance_trigger_harm_rate": None if not provenance_family else provenance_family.get("trigger_harm_rate"),
            },
            "label_summary": primary.get("label_summary", {}),
        },
        "artifacts": {
            "trace": str(run_dir / "compute_value_trace.jsonl"),
            "frontier": str(run_dir / "compute_value_frontier.json"),
        },
    }
    save_json(run_dir / "compute_value_summary.json", summary)
    return summary
