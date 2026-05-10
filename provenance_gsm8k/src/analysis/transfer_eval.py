from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score

from provenance_gsm8k.src.analysis.router_models import (
    DEFAULT_SCALAR_KEYS,
    build_router_feature_families,
    fit_router_model,
    safe_auc,
    score_router_model,
)
from provenance_gsm8k.src.utils.metrics import numeric_equal
from provenance_gsm8k.src.utils.io import load_pickle, save_json


def _best_accuracy_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yp = np.asarray(y_prob, dtype=np.float64)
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


def _majority_answer(preds: list[str]) -> str:
    counts = {}
    for pred in preds:
        counts[pred] = counts.get(pred, 0) + 1
    return max(sorted(counts), key=lambda key: counts[key]) if counts else "NULL"


def _accuracy(preds: list[str], golds: list[str]) -> float:
    if not preds:
        return 0.0
    return float(np.mean([1.0 if numeric_equal(p, g) else 0.0 for p, g in zip(preds, golds)]))


def _evaluate_majority(sample_rows: list[dict[str, Any]], trigger_flags: list[bool], *, n_trigger: int) -> tuple[float, float]:
    preds = []
    calls = 0
    golds = [str(row["gold_answer"]) for row in sample_rows]
    for row, trigger in zip(sample_rows, trigger_flags):
        base_pred = str(row["baseline_pred"])
        sampled_preds = list(row.get("sampled_preds", []))
        if trigger:
            preds.append(_majority_answer([base_pred] + sampled_preds[: max(0, n_trigger - 1)]))
            calls += 1 + max(0, n_trigger - 1)
        else:
            preds.append(base_pred)
            calls += 1
    return _accuracy(preds, golds), float(calls / max(1, len(sample_rows)))


def load_transfer_bundle(run_dir: Path) -> dict[str, Any]:
    cfg = json.loads((run_dir / "config.snapshot.json").read_text(encoding="utf-8"))
    raw_payload = load_pickle(run_dir / "raw.pkl")
    basis = load_pickle(run_dir / "basis.pkl")
    decode_trace = [
        json.loads(line)
        for line in (run_dir / "decode_trace.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        "run_dir": str(run_dir),
        "cfg": cfg,
        "raw_payload": raw_payload,
        "basis": basis,
        "decode_trace": decode_trace,
    }


def evaluate_transfer_pair(
    source_bundle: dict[str, Any],
    target_bundle: dict[str, Any],
    *,
    primary_quantile: float,
) -> dict[str, Any]:
    source_cfg = source_bundle["cfg"]
    source_basis = source_bundle["basis"]
    source_raw = source_bundle["raw_payload"]
    target_basis = target_bundle["basis"]
    target_raw = target_bundle["raw_payload"]
    target_trace = target_bundle["decode_trace"]

    scalar_keys = list(
        source_cfg.get("decode", {}).get(
            "scalar_keys",
            source_cfg.get("predictive", {}).get("scalar_keys", DEFAULT_SCALAR_KEYS),
        )
    )
    source_features = build_router_feature_families(source_basis, source_raw, scalar_keys=scalar_keys)
    target_features = build_router_feature_families(target_basis, target_raw, scalar_keys=scalar_keys)
    source_y = np.asarray(source_basis.get("correct", []), dtype=np.int64)
    target_y = np.asarray(target_basis.get("correct", []), dtype=np.int64)
    source_wrong = 1 - source_y
    target_wrong = 1 - target_y

    target_sample_id_to_trace = {int(row["sample_id"]): row for row in target_trace}
    eval_sample_rows = [target_sample_id_to_trace[int(sample_id)] for sample_id in target_basis.get("sample_ids", []) if int(sample_id) in target_sample_id_to_trace]
    n_trigger = max(2, int(source_cfg.get("decode", {}).get("trigger_samples", 3)))

    predictive_rows = {}
    threshold_rows = {}
    for family_name in ("scalar_only", "scalar_plus_provenance", "hidden_probe"):
        if family_name not in source_features or family_name not in target_features:
            continue
        model = fit_router_model(np.asarray(source_features[family_name]["X"], dtype=np.float32), source_y, seed=int(source_cfg.get("seed", 42)) + 509)
        source_logits, source_prob = score_router_model(model, np.asarray(source_features[family_name]["X"], dtype=np.float32))
        target_logits, target_prob = score_router_model(model, np.asarray(target_features[family_name]["X"], dtype=np.float32))
        threshold_rows[family_name] = float(np.quantile(-source_logits, float(primary_quantile)))
        predictive_rows[family_name] = {
            "auc_wrong_answer": safe_auc(target_wrong, -target_logits),
            "accuracy_correct_answer": float(
                accuracy_score(target_y, (target_prob >= _best_accuracy_threshold(source_y, source_prob)).astype(int))
            ),
            "mean_failure_score": float(np.mean(-target_logits)),
            "trigger_threshold": threshold_rows[family_name],
            "target_trigger_rate": float(np.mean((-target_logits) >= threshold_rows[family_name])),
            "failure_score": (-target_logits).astype(np.float32),
        }

    target_sample_ids = [int(sample_id) for sample_id in target_basis.get("sample_ids", [])]
    scalar_failures = {}
    target_scalars = target_basis.get("scalars", {}) or {}
    if "s1_margin_final" in target_scalars:
        scalar_failures["scalar_margin"] = -np.asarray(target_scalars["s1_margin_final"], dtype=np.float32)
    if "s2_entropy_final" in target_scalars:
        scalar_failures["scalar_entropy"] = np.asarray(target_scalars["s2_entropy_final"], dtype=np.float32)
    if "s3_answer_prob_final" in target_scalars:
        scalar_failures["scalar_answer_prob"] = -np.asarray(target_scalars["s3_answer_prob_final"], dtype=np.float32)

    source_scalars = source_basis.get("scalars", {}) or {}
    scalar_thresholds = {}
    if "s1_margin_final" in source_scalars:
        scalar_thresholds["scalar_margin"] = float(np.quantile(-np.asarray(source_scalars["s1_margin_final"], dtype=np.float32), float(primary_quantile)))
    if "s2_entropy_final" in source_scalars:
        scalar_thresholds["scalar_entropy"] = float(np.quantile(np.asarray(source_scalars["s2_entropy_final"], dtype=np.float32), float(primary_quantile)))
    if "s3_answer_prob_final" in source_scalars:
        scalar_thresholds["scalar_answer_prob"] = float(np.quantile(-np.asarray(source_scalars["s3_answer_prob_final"], dtype=np.float32), float(primary_quantile)))

    target_index = {sample_id: idx for idx, sample_id in enumerate(target_sample_ids)}
    routing = {}
    for strategy_name, family_name in (
        ("trigger_sc_provenance", "scalar_plus_provenance"),
        ("trigger_sc_hidden_probe", "hidden_probe"),
    ):
        if family_name not in predictive_rows:
            continue
        flags = []
        for row in eval_sample_rows:
            idx = target_index[int(row["sample_id"])]
            flags.append(bool(predictive_rows[family_name]["failure_score"][idx] >= threshold_rows[family_name]))
        acc, avg_calls = _evaluate_majority(eval_sample_rows, flags, n_trigger=n_trigger)
        routing[strategy_name] = {
            "accuracy": acc,
            "avg_calls_per_sample": avg_calls,
            "gain_over_baseline": acc - _accuracy(
                [str(row["baseline_pred"]) for row in eval_sample_rows],
                [str(row["gold_answer"]) for row in eval_sample_rows],
            ),
        }

    for scalar_name, threshold in scalar_thresholds.items():
        flags = []
        for row in eval_sample_rows:
            idx = target_index[int(row["sample_id"])]
            flags.append(bool(scalar_failures[scalar_name][idx] >= threshold))
        acc, avg_calls = _evaluate_majority(eval_sample_rows, flags, n_trigger=n_trigger)
        routing[f"trigger_sc_{scalar_name}"] = {
            "accuracy": acc,
            "avg_calls_per_sample": avg_calls,
            "gain_over_baseline": acc - _accuracy(
                [str(row["baseline_pred"]) for row in eval_sample_rows],
                [str(row["gold_answer"]) for row in eval_sample_rows],
            ),
        }

    scalar_routing_rows = {
        name: payload
        for name, payload in routing.items()
        if name.startswith("trigger_sc_scalar_")
    }
    best_scalar_name = max(scalar_routing_rows, key=lambda key: float(scalar_routing_rows[key]["accuracy"])) if scalar_routing_rows else None
    provenance_auc = predictive_rows.get("scalar_plus_provenance", {}).get("auc_wrong_answer")
    scalar_auc = predictive_rows.get("scalar_only", {}).get("auc_wrong_answer")
    result = {
        "source_run": source_bundle["run_dir"],
        "target_run": target_bundle["run_dir"],
        "primary_quantile": float(primary_quantile),
        "predictive": {
            "scalar_only_auc_wrong_answer": scalar_auc,
            "provenance_auc_wrong_answer": provenance_auc,
            "hidden_probe_auc_wrong_answer": predictive_rows.get("hidden_probe", {}).get("auc_wrong_answer"),
            "provenance_auc_gain_over_scalar": (
                None if provenance_auc is None or scalar_auc is None else float(provenance_auc - scalar_auc)
            ),
        },
        "routing": {
            "strategies": routing,
            "best_scalar_name": best_scalar_name,
            "provenance_gain_over_best_scalar": (
                None
                if best_scalar_name is None or "trigger_sc_provenance" not in routing
                else float(routing["trigger_sc_provenance"]["accuracy"] - routing[best_scalar_name]["accuracy"])
            ),
        },
    }
    return result


def save_transfer_eval(path: Path, rows: list[dict[str, Any]]) -> None:
    save_json(path, {"rows": rows, "n_pairs": int(len(rows))})
