from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from provenance_gsm8k.src.utils.io import load_pickle


def _json_hash(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _array_hash(values: Any, *, allow_nan: bool = True) -> str:
    arr = np.asarray(values)
    if allow_nan and np.issubdtype(arr.dtype, np.floating):
        arr = np.nan_to_num(arr, nan=-999999.0, posinf=999999.0, neginf=-999999.0)
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    yy = np.asarray(y_true, dtype=np.int64)
    ss = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(ss)
    yy = yy[mask]
    ss = ss[mask]
    if yy.size == 0 or len(np.unique(yy)) < 2:
        return None
    try:
        return float(roc_auc_score(yy, ss))
    except Exception:
        return None


def _float_array(values: list[Any] | np.ndarray) -> np.ndarray:
    return np.asarray([np.nan if v is None else float(v) for v in values], dtype=np.float32)


def _outcome_scalar_gap(records: list[dict[str, Any]], scalar_keys: list[str]) -> dict[str, Any]:
    if not records:
        return {}
    correct = np.asarray([1 if row.get("correct") else 0 for row in records], dtype=np.int64)
    out = {}
    for key in scalar_keys:
        values = _float_array([row.get("scalars", {}).get(key) for row in records])
        correct_vals = values[(correct == 1) & np.isfinite(values)]
        wrong_vals = values[(correct == 0) & np.isfinite(values)]
        if correct_vals.size == 0 and wrong_vals.size == 0:
            continue
        correct_mean = float(np.mean(correct_vals)) if correct_vals.size else None
        wrong_mean = float(np.mean(wrong_vals)) if wrong_vals.size else None
        gap = None
        if correct_mean is not None and wrong_mean is not None:
            gap = float(correct_mean - wrong_mean)
        out[key] = {
            "correct_mean": correct_mean,
            "wrong_mean": wrong_mean,
            "gap_correct_minus_wrong": gap,
        }
    return out


def _preview_records(
    records: list[dict[str, Any]],
    *,
    predicate,
    sort_key,
    reverse: bool,
    limit: int,
) -> list[dict[str, Any]]:
    rows = [row for row in records if predicate(row)]
    rows = sorted(rows, key=sort_key, reverse=reverse)[:limit]
    out = []
    for row in rows:
        out.append(
            {
                "sample_id": int(row.get("sample_id", -1)),
                "correct": bool(row.get("correct")),
                "error_type": row.get("error_type"),
                "gold_answer": row.get("gold_answer"),
                "final_answer": row.get("final_answer"),
                "s1_margin_final": row.get("scalars", {}).get("s1_margin_final"),
                "s2_entropy_final": row.get("scalars", {}).get("s2_entropy_final"),
                "s3_answer_prob_final": row.get("scalars", {}).get("s3_answer_prob_final"),
            }
        )
    return out


def _summarize_series(values: list[float], threshold: float | None = None) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {}
    out = {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "positive_fraction": float(np.mean(arr > 0.0)),
        "nonnegative_fraction": float(np.mean(arr >= 0.0)),
    }
    if threshold is not None:
        out["threshold"] = float(threshold)
        out["threshold_pass_fraction"] = float(np.mean(arr >= float(threshold)))
    return out


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_run_trace(
    cfg: dict[str, Any],
    raw_payload: dict[str, Any],
    basis: dict[str, Any],
    within_bin: dict[str, Any] | None,
    predictive: dict[str, Any] | None,
    decode: dict[str, Any] | None,
    run_dir: Path,
    phase_timings: dict[str, float] | None = None,
) -> dict[str, Any]:
    records = list(raw_payload.get("records", []))
    scalar_keys = sorted(records[0].get("scalars", {}).keys()) if records else []
    sample_ids = np.asarray(basis.get("sample_ids", []), dtype=np.int64)
    correct = np.asarray(basis.get("correct", []), dtype=np.int64)
    wrong = 1 - correct
    preview_limit = int(cfg.get("tracking", {}).get("example_limit", 5))
    trace_thresholds = cfg.get("tracking", {}).get("predictive_trace_thresholds", {})
    auc_trace_threshold = (
        float(trace_thresholds.get("auc_gain")) if trace_thresholds.get("auc_gain") is not None else None
    )
    acc_trace_threshold = (
        float(trace_thresholds.get("accuracy_gain")) if trace_thresholds.get("accuracy_gain") is not None else None
    )

    error_type_counts: dict[str, int] = {}
    for row in records:
        key = str(row.get("error_type", "unknown"))
        error_type_counts[key] = error_type_counts.get(key, 0) + 1

    router_payload = load_pickle(run_dir / "router_models.pkl") if (run_dir / "router_models.pkl").exists() else {}
    provenance_failure = None
    provenance_failure_auc = None
    if (router_payload.get("families", {}) or {}).get("scalar_plus_provenance") is not None:
        provenance_failure = np.asarray(
            router_payload["families"]["scalar_plus_provenance"]["failure_score"],
            dtype=np.float32,
        )
        provenance_failure_auc = _safe_auc(wrong, provenance_failure)
    elif "supervised" in basis and "pi_sup" in basis["supervised"]:
        provenance_failure = -np.asarray(basis["supervised"]["pi_sup"], dtype=np.float32)
        provenance_failure_auc = _safe_auc(wrong, provenance_failure)

    scalar_failure_scores: dict[str, np.ndarray] = {}
    scalar_auc: dict[str, float | None] = {}
    scalar_sources = {
        "scalar_margin_failure": lambda values: -values,
        "scalar_entropy_failure": lambda values: values,
        "scalar_answer_prob_failure": lambda values: -values,
    }
    scalar_map = {
        "scalar_margin_failure": "s1_margin_final",
        "scalar_entropy_failure": "s2_entropy_final",
        "scalar_answer_prob_failure": "s3_answer_prob_final",
    }
    for trace_name, scalar_key in scalar_map.items():
        if scalar_key not in basis.get("scalars", {}):
            continue
        values = np.asarray(basis["scalars"][scalar_key], dtype=np.float32)
        transformed = scalar_sources[trace_name](values)
        scalar_failure_scores[trace_name] = transformed
        scalar_auc[trace_name] = _safe_auc(wrong, transformed)

    detector_ranking = []
    if provenance_failure_auc is not None:
        detector_ranking.append(("provenance_failure", provenance_failure_auc))
    detector_ranking.extend(
        (name, auc) for name, auc in scalar_auc.items() if auc is not None
    )
    detector_ranking = sorted(detector_ranking, key=lambda item: float(item[1]), reverse=True)
    best_scalar_detector = next((item for item in detector_ranking if item[0] != "provenance_failure"), None)

    within_scalar_summaries = {}
    best_within_scalar = None
    best_within_delta = None
    if within_bin:
        for scalar_name, payload in (within_bin.get("scalar_results", {}) or {}).items():
            summary = payload.get("summary", {})
            within_scalar_summaries[scalar_name] = summary
            delta = summary.get("delta_acc_mean")
            if delta is None:
                continue
            if best_within_delta is None or float(delta) > float(best_within_delta):
                best_within_scalar = str(scalar_name)
                best_within_delta = float(delta)

    predictive_splits = list((predictive or {}).get("splits", []))
    predictive_auc_gains = [float(item.get("improvement", {}).get("auc_gain")) for item in predictive_splits]
    predictive_acc_gains = [float(item.get("improvement", {}).get("accuracy_gain")) for item in predictive_splits]
    threshold_rows = [item.get("thresholds", {}) for item in predictive_splits]
    ms_thresholds = [float(item.get("M_s")) for item in threshold_rows if item.get("M_s") is not None]
    msp_thresholds = [float(item.get("M_s_plus_pi")) for item in threshold_rows if item.get("M_s_plus_pi") is not None]

    strategy_ranking = []
    if decode:
        strategy_ranking = sorted(
            (
                {"strategy": str(name), "accuracy": float(value)}
                for name, value in (decode.get("accuracy", {}) or {}).items()
                if value is not None
            ),
            key=lambda item: item["accuracy"],
            reverse=True,
        )

    budget_sweep = _load_json(run_dir / "budget_sweep.json") or {}
    mechanistic = _load_json(run_dir / "mechanistic_summary.json") or {}
    frontier_rows = list(budget_sweep.get("frontier", []))
    provenance_frontier_rows = [
        row
        for row in frontier_rows
        if str(row.get("strategy", "")).startswith("trigger_sc_provenance")
        and bool(row.get("is_pareto"))
    ]

    top_failure_examples = []
    if provenance_failure is not None and records:
        by_sample_id = {int(row.get("sample_id", -1)): row for row in records}
        ranked = np.argsort(provenance_failure)[::-1][:preview_limit]
        for idx in ranked:
            row = by_sample_id.get(int(sample_ids[idx]))
            if not row:
                continue
            top_failure_examples.append(
                {
                    "sample_id": int(sample_ids[idx]),
                    "failure_score": float(provenance_failure[idx]),
                    "correct": bool(row.get("correct")),
                    "error_type": row.get("error_type"),
                    "gold_answer": row.get("gold_answer"),
                    "final_answer": row.get("final_answer"),
                    "s1_margin_final": row.get("scalars", {}).get("s1_margin_final"),
                    "s2_entropy_final": row.get("scalars", {}).get("s2_entropy_final"),
                }
            )

    return {
        "run": {
            "run_name": str(run_dir.name),
            "seed": int(cfg.get("seed", 42)),
            "model_path": cfg.get("model", {}).get("model_path"),
            "dataset": cfg.get("dataset", {}),
        },
        "fingerprint": {
            "n_samples": int(len(sample_ids)),
            "config_sha256": _json_hash(cfg),
            "sample_ids_sha256": _array_hash(sample_ids, allow_nan=False),
            "correct_sha256": _array_hash(correct, allow_nan=False),
            "pca_coords_sha256": _array_hash(np.asarray(basis.get("pca", {}).get("coords", []), dtype=np.float32)),
            "pca_residualization_mode": ((basis.get("pca", {}) or {}).get("residualization", {}) or {}).get("mode"),
            "pca_residualization_r2_total": ((basis.get("pca", {}) or {}).get("residualization", {}) or {}).get(
                "scalar_explained_variance_r2_total"
            ),
            "pi_sup_sha256": (
                _array_hash(np.asarray(basis.get("supervised", {}).get("pi_sup", []), dtype=np.float32))
                if basis.get("supervised", {}).get("pi_sup") is not None
                else None
            ),
            "scalar_sha256": {
                key: _array_hash(np.asarray(values, dtype=np.float32))
                for key, values in (basis.get("scalars", {}) or {}).items()
            },
        },
        "collect": {
            "n_records": int(len(records)),
            "accuracy": float(np.mean(correct)) if correct.size else 0.0,
            "correct_count": int(np.sum(correct)) if correct.size else 0,
            "wrong_count": int(np.sum(wrong)) if wrong.size else 0,
            "null_answer_rate": float(
                np.mean(
                    [
                        str(row.get("final_answer", "")).strip().upper() in {"", "NULL", "NONE"}
                        for row in records
                    ]
                )
            )
            if records
            else 0.0,
            "error_type_counts": error_type_counts,
            "outcome_scalar_gap": _outcome_scalar_gap(records, scalar_keys),
            "top_high_margin_failures": _preview_records(
                records,
                predicate=lambda row: not bool(row.get("correct")),
                sort_key=lambda row: float(row.get("scalars", {}).get("s1_margin_final") or float("-inf")),
                reverse=True,
                limit=preview_limit,
            ),
            "top_low_margin_successes": _preview_records(
                records,
                predicate=lambda row: bool(row.get("correct")),
                sort_key=lambda row: float(row.get("scalars", {}).get("s1_margin_final") or float("inf")),
                reverse=False,
                limit=preview_limit,
            ),
        },
        "error_detection": {
            "target": "wrong_answer",
            "detector_auc": {
                "provenance_failure": provenance_failure_auc,
                **scalar_auc,
            },
            "detector_ranking": [
                {"name": name, "auc": float(auc)}
                for name, auc in detector_ranking
            ],
            "provenance_minus_best_scalar_auc": (
                None
                if provenance_failure_auc is None or best_scalar_detector is None
                else float(provenance_failure_auc - float(best_scalar_detector[1]))
            ),
            "top_failure_examples": top_failure_examples,
        },
        "within_bin": {
            "best_scalar": best_within_scalar,
            "best_delta_acc_mean": best_within_delta,
            "scalar_summaries": within_scalar_summaries,
            "top_examples": (
                ((within_bin or {}).get("scalar_results", {}) or {}).get(best_within_scalar, {}).get("top_examples", [])
                if best_within_scalar is not None
                else []
            )[:preview_limit],
        },
        "predictive": {
            "evaluation": (predictive or {}).get("evaluation", {}),
            "mean_improvement": (predictive or {}).get("improvement", {}),
            "improvement_lower_bounds": (predictive or {}).get("improvement_lower_bounds", {}),
            "bootstrap": (predictive or {}).get("bootstrap", {}),
            "worst_split": (predictive or {}).get("worst_split", {}),
            "auc_gain_distribution": _summarize_series(predictive_auc_gains, threshold=auc_trace_threshold),
            "accuracy_gain_distribution": _summarize_series(predictive_acc_gains, threshold=acc_trace_threshold),
            "threshold_summary": {
                "M_s_mean": float(np.mean(ms_thresholds)) if ms_thresholds else None,
                "M_s_plus_pi_mean": float(np.mean(msp_thresholds)) if msp_thresholds else None,
            },
            "joint_pass_fraction": (
                float(
                    np.mean(
                        [
                            (
                                (auc_trace_threshold is None or auc >= auc_trace_threshold)
                                and (acc_trace_threshold is None or acc >= acc_trace_threshold)
                            )
                            for auc, acc in zip(predictive_auc_gains, predictive_acc_gains)
                        ]
                    )
                )
                if predictive_auc_gains and predictive_acc_gains
                else None
            ),
        },
        "decode": {
            "summary": decode or {},
            "strategy_ranking": strategy_ranking[:8],
            "trace_artifact": str(run_dir / "decode_trace.jsonl"),
            "frontier_summary": {
                "n_frontier_rows": int(len(frontier_rows)),
                "provenance_on_frontier": bool(provenance_frontier_rows),
                "best_provenance_frontier_accuracy": (
                    None
                    if not provenance_frontier_rows
                    else float(max(float(row.get("accuracy", 0.0)) for row in provenance_frontier_rows))
                ),
                "frontier_gain_over_best_scalar": ((decode or {}).get("efficiency", {}) or {}).get(
                    "frontier_gain_over_best_scalar"
                ),
                "frontier_area_gain_over_best_scalar": ((decode or {}).get("efficiency", {}) or {}).get(
                    "frontier_area_gain_over_best_scalar"
                ),
            },
        },
        "mechanistic": {
            "n_exemplars": mechanistic.get("n_exemplars"),
            "best_scalar_detector": mechanistic.get("best_scalar_detector"),
            "disagreement_counts": mechanistic.get("disagreement_counts", {}),
        },
        "pipeline_timing": phase_timings or {},
        "artifacts": {
            "analysis_json": str(run_dir / "analysis.json"),
            "collect_summary_json": str(run_dir / "collect_summary.json"),
            "within_bin_json": str(run_dir / "within_bin.json"),
            "predictive_models_json": str(run_dir / "predictive_models.json"),
            "predictive_sweep_json": str(run_dir / "predictive_sweep.json"),
            "predictive_bootstrap_json": str(run_dir / "predictive_bootstrap.json"),
            "decode_ablation_json": str(run_dir / "decode_ablation.json"),
            "router_models_summary_json": str(run_dir / "router_models_summary.json"),
            "budget_sweep_json": str(run_dir / "budget_sweep.json"),
            "risk_coverage_json": str(run_dir / "risk_coverage.json"),
            "selective_frontier_csv": str(run_dir / "selective_frontier.csv"),
            "mechanistic_summary_json": str(run_dir / "mechanistic_summary.json"),
            "error_taxonomy_json": str(run_dir / "error_taxonomy.json"),
            "run_trace_summary_json": str(run_dir / "run_trace_summary.json"),
        },
    }
