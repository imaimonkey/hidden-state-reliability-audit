from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from provenance_gsm8k.src.decompose.pca_basis import build_hidden_matrix
from provenance_gsm8k.src.decompose.supervised_basis import quantile_bin_assign
from provenance_gsm8k.src.utils.io import save_json, save_pickle

EPS = 1e-7
ROUTER_FAMILIES = ("scalar_only", "scalar_plus_provenance", "hidden_probe")
DEFAULT_SCALAR_KEYS = ["s1_margin_final", "s2_entropy_final", "s3_answer_prob_final"]


def _fill_nan_matrix(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    for c in range(out.shape[1]):
        col = out[:, c]
        finite = np.isfinite(col)
        fill = float(np.nanmedian(col[finite])) if np.any(finite) else 0.0
        out[:, c] = np.nan_to_num(col, nan=fill, posinf=fill, neginf=fill)
    return out


def _build_scalar_matrix(basis: dict[str, Any], keys: list[str]) -> tuple[np.ndarray, list[str]]:
    cols = []
    names = []
    scalars = basis.get("scalars", {}) or {}
    for key in keys:
        if key not in scalars:
            continue
        cols.append(np.asarray(scalars[key], dtype=np.float32))
        names.append(str(key))
    if not cols:
        fallback = np.asarray(scalars.get("s1_margin_final", np.zeros((len(basis.get("correct", [])),))), dtype=np.float32)
        cols = [fallback]
        names = ["s1_margin_final"]
    return _fill_nan_matrix(np.stack(cols, axis=1)), names


def build_router_feature_families(
    basis: dict[str, Any],
    raw_payload: dict[str, Any] | None,
    *,
    scalar_keys: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    scalar_keys = list(scalar_keys or DEFAULT_SCALAR_KEYS)
    xs, used_scalar_keys = _build_scalar_matrix(basis, scalar_keys)
    pi = _fill_nan_matrix(np.asarray(basis.get("pca", {}).get("coords", []), dtype=np.float32))

    families = {
        "scalar_only": {
            "X": xs,
            "feature_names": list(used_scalar_keys),
            "source": "scalar_confidence",
        },
        "scalar_plus_provenance": {
            "X": np.concatenate([xs, pi], axis=1),
            "feature_names": list(used_scalar_keys) + [f"pca_{i}" for i in range(pi.shape[1])],
            "source": "scalar_plus_pca_provenance",
        },
    }

    if raw_payload is not None:
        hidden, _, _, _, _, _ = build_hidden_matrix(
            raw_payload,
            anchor=str(basis.get("meta", {}).get("anchor", "final")),
            layer_keys=list(basis.get("meta", {}).get("layers", [])) or None,
        )
        hidden = _fill_nan_matrix(hidden)
        families["hidden_probe"] = {
            "X": hidden,
            "feature_names": [f"h_{i}" for i in range(hidden.shape[1])],
            "source": "full_hidden_probe",
        }

    return families


def build_scalar_stratified_folds(
    scalar_values: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int,
    n_bins: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    values = np.asarray(scalar_values, dtype=np.float32)
    labels = np.asarray(y, dtype=np.int64)
    values = np.nan_to_num(values, nan=float(np.nanmedian(values)) if np.any(np.isfinite(values)) else 0.0)
    fold_ids = np.full((len(labels),), -1, dtype=np.int64)
    bins, edges = quantile_bin_assign(values, n_bins=n_bins)
    rng = np.random.default_rng(seed)

    group_keys = []
    if len(np.unique(labels)) >= 2:
        for b in np.unique(bins):
            for label in np.unique(labels):
                group_keys.append((int(b), int(label)))
    else:
        group_keys = [(int(b), None) for b in np.unique(bins)]

    fold_offset = 0
    for bin_id, label in group_keys:
        mask = bins == bin_id
        if label is not None:
            mask = mask & (labels == label)
        idx = np.where(mask)[0]
        if idx.size == 0:
            continue
        rng.shuffle(idx)
        for local_pos, sample_idx in enumerate(idx):
            fold_ids[int(sample_idx)] = int((fold_offset + local_pos) % n_folds)
        fold_offset = int((fold_offset + idx.size) % n_folds)

    leftover = np.where(fold_ids < 0)[0]
    if leftover.size:
        rng.shuffle(leftover)
        for local_pos, sample_idx in enumerate(leftover):
            fold_ids[int(sample_idx)] = int(local_pos % n_folds)

    assignments = []
    for eval_fold in range(n_folds):
        calibration_fold = int((eval_fold + 1) % n_folds)
        train_folds = [int(f) for f in range(n_folds) if f not in {eval_fold, calibration_fold}]
        assignments.append(
            {
                "eval_fold": int(eval_fold),
                "calibration_fold": int(calibration_fold),
                "train_folds": train_folds,
            }
        )

    fold_stats = []
    for fold in range(n_folds):
        idx = np.where(fold_ids == fold)[0]
        fold_stats.append(
            {
                "fold": int(fold),
                "n": int(idx.size),
                "label_hist": {
                    str(int(label)): int(np.sum(labels[idx] == label))
                    for label in np.unique(labels)
                },
                "scalar_mean": float(np.mean(values[idx])) if idx.size else None,
            }
        )

    return fold_ids, {
        "n_folds": int(n_folds),
        "n_bins": int(n_bins),
        "edges": np.asarray(edges, dtype=np.float32).astype(float).tolist(),
        "assignments": assignments,
        "fold_stats": fold_stats,
    }


def fit_router_model(x_train: np.ndarray, y_train: np.ndarray, *, seed: int) -> dict[str, Any]:
    x_train = _fill_nan_matrix(x_train)
    y_train = np.asarray(y_train, dtype=np.int64)
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)

    if len(np.unique(y_train)) >= 2:
        clf = LogisticRegression(max_iter=800, class_weight="balanced", random_state=seed)
        clf.fit(x_scaled, y_train)
        return {
            "mode": "logreg",
            "scaler_mean": scaler.mean_.astype(np.float32),
            "scaler_scale": scaler.scale_.astype(np.float32),
            "coef": clf.coef_.astype(np.float32),
            "intercept": clf.intercept_.astype(np.float32),
            "classes": [int(v) for v in clf.classes_.tolist()],
        }

    p = float(np.mean(y_train)) if len(y_train) else 0.5
    p = float(np.clip(p, EPS, 1.0 - EPS))
    return {
        "mode": "constant_fallback_single_label_train",
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "coef": np.zeros((1, x_train.shape[1]), dtype=np.float32),
        "intercept": np.asarray([float(np.log(p / (1.0 - p)))], dtype=np.float32),
        "classes": [0, 1],
    }


def score_router_model(model: dict[str, Any], x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xx = _fill_nan_matrix(x)
    mean = np.asarray(model["scaler_mean"], dtype=np.float32)
    scale = np.asarray(model["scaler_scale"], dtype=np.float32)
    scale = np.where(scale < 1e-6, 1.0, scale)
    zz = (xx - mean) / scale
    coef = np.asarray(model["coef"], dtype=np.float32)
    intercept = np.asarray(model["intercept"], dtype=np.float32).reshape(-1)[0]
    logits = (zz @ coef.reshape(-1, 1)).reshape(-1) + float(intercept)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    return logits.astype(np.float32), probs.astype(np.float32)


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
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


def _safe_quantile(values: np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.quantile(arr, q))


def _best_accuracy_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    candidates = np.unique(np.concatenate([[0.0, 0.5, 1.0], np.round(np.asarray(y_prob, dtype=np.float64), 8)]))
    best_threshold = 0.5
    best_accuracy = -1.0
    labels = np.asarray(y_true, dtype=np.int64)
    for threshold in candidates:
        acc = float(accuracy_score(labels, (y_prob >= float(threshold)).astype(int)))
        if acc > best_accuracy + 1e-12 or (
            abs(acc - best_accuracy) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
        ):
            best_accuracy = acc
            best_threshold = float(threshold)
    return float(best_threshold)


def cross_fit_router_family(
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
    fold_ids, split_meta = build_scalar_stratified_folds(
        scalar_values=scalar_values,
        y=labels,
        n_folds=n_folds,
        n_bins=n_bins,
        seed=seed,
    )

    threshold_quantiles = sorted({float(q) for q in threshold_quantiles})
    failure_scores = np.full((len(labels),), np.nan, dtype=np.float32)
    correct_prob = np.full((len(labels),), np.nan, dtype=np.float32)
    calibrated_thresholds = {
        f"{q:.2f}": np.full((len(labels),), np.nan, dtype=np.float32)
        for q in threshold_quantiles
    }
    fold_models = []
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
        calib_failure = -calib_logits
        eval_failure = -eval_logits
        failure_scores[eval_idx] = eval_failure
        correct_prob[eval_idx] = eval_prob

        threshold_map = {}
        for q in threshold_quantiles:
            threshold = _safe_quantile(calib_failure, q)
            calibrated_thresholds[f"{q:.2f}"][eval_idx] = threshold
            threshold_map[f"{q:.2f}"] = float(threshold)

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
                "train_auc": safe_auc(labels[train_idx], train_prob),
                "calibration_auc": safe_auc(labels[calib_idx], calib_prob),
                "eval_auc": safe_auc(labels[eval_idx], eval_prob),
                "thresholds": threshold_map,
            }
        )
        fold_models.append(
            {
                "eval_fold": eval_fold,
                "calibration_fold": calibration_fold,
                "train_folds": list(assignment["train_folds"]),
                "model": model,
            }
        )

    wrong = 1 - labels
    auc = safe_auc(wrong, failure_scores)
    acc_threshold = _best_accuracy_threshold(labels, np.nan_to_num(correct_prob, nan=float(np.nanmean(correct_prob))))
    overall_accuracy = float(accuracy_score(labels, (correct_prob >= acc_threshold).astype(int)))
    return {
        "fold_ids": fold_ids.astype(int).tolist(),
        "split_meta": split_meta,
        "folds": fold_rows,
        "models": fold_models,
        "failure_score": failure_scores.astype(np.float32),
        "correct_prob": correct_prob.astype(np.float32),
        "thresholds": calibrated_thresholds,
        "summary": {
            "crossfit_auc_wrong_answer": auc,
            "crossfit_accuracy_correct_answer": overall_accuracy,
            "accuracy_threshold": float(acc_threshold),
            "n_samples": int(len(labels)),
        },
    }


def fit_router_families(
    basis: dict[str, Any],
    raw_payload: dict[str, Any] | None,
    cfg: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    scalar_keys = list(
        cfg.get("decode", {}).get(
            "scalar_keys",
            cfg.get("predictive", {}).get("scalar_keys", DEFAULT_SCALAR_KEYS),
        )
    )
    families = build_router_feature_families(basis, raw_payload, scalar_keys=scalar_keys)
    scalar_split_key = scalar_keys[0] if scalar_keys else "s1_margin_final"
    scalar_values = np.asarray((basis.get("scalars", {}) or {}).get(scalar_split_key, []), dtype=np.float32)
    if scalar_values.size == 0:
        scalar_values = np.asarray((basis.get("scalars", {}) or {}).get("s1_margin_final", []), dtype=np.float32)
    y = np.asarray(basis.get("correct", []), dtype=np.int64)
    decode_cfg = cfg.get("decode", {})
    n_folds = int(decode_cfg.get("crossfit_folds", 4))
    n_bins = int(decode_cfg.get("crossfit_split_bins", cfg.get("predictive", {}).get("split_bins", 20)))
    seed = int(cfg.get("seed", 42)) + 211
    budget_quantiles = decode_cfg.get("budget_quantiles")
    if not budget_quantiles:
        budget_quantiles = [round(v, 2) for v in np.arange(0.50, 0.91, 0.05)]

    router_payload = {
        "scalar_keys": scalar_keys,
        "split_scalar_key": scalar_split_key,
        "threshold_quantiles": [float(q) for q in budget_quantiles],
        "families": {},
    }
    for family_name in ROUTER_FAMILIES:
        if family_name not in families:
            continue
        family = families[family_name]
        result = cross_fit_router_family(
            x=np.asarray(family["X"], dtype=np.float32),
            y=y,
            scalar_values=scalar_values,
            n_folds=n_folds,
            n_bins=n_bins,
            seed=seed,
            threshold_quantiles=[float(q) for q in budget_quantiles],
        )
        result["feature_names"] = family["feature_names"]
        result["source"] = family["source"]
        router_payload["families"][family_name] = result

    save_pickle(run_dir / "router_models.pkl", router_payload)
    save_json(run_dir / "router_models_summary.json", summarize_router_payload(router_payload))
    return router_payload


def summarize_router_payload(router_payload: dict[str, Any]) -> dict[str, Any]:
    out = {
        "scalar_keys": list(router_payload.get("scalar_keys", [])),
        "split_scalar_key": router_payload.get("split_scalar_key"),
        "threshold_quantiles": list(router_payload.get("threshold_quantiles", [])),
        "families": {},
    }
    for family_name, payload in (router_payload.get("families", {}) or {}).items():
        out["families"][family_name] = {
            "source": payload.get("source"),
            "n_features": int(len(payload.get("feature_names", []))),
            "summary": payload.get("summary", {}),
            "split_meta": payload.get("split_meta", {}),
            "folds": payload.get("folds", []),
        }
    return out


def evaluate_budget_rows(
    *,
    strategies: dict[str, dict[str, Any]],
    primary_quantile: float,
    output_csv: Path | None = None,
) -> list[dict[str, Any]]:
    rows = []
    for strategy_name, payload in strategies.items():
        row = {
            "strategy": str(strategy_name),
            "threshold_quantile": float(payload.get("threshold_quantile", primary_quantile)),
            "accuracy": float(payload.get("accuracy", 0.0)),
            "avg_calls_per_sample": float(payload.get("avg_calls_per_sample", 0.0)),
            "trigger_rate": float(payload.get("trigger_rate", 0.0)),
            "gain_over_baseline": float(payload.get("gain_over_baseline", 0.0)),
        }
        rows.append(row)

    rows.sort(key=lambda row: (row["avg_calls_per_sample"], -row["accuracy"], row["strategy"]))
    for i, row in enumerate(rows):
        dominated = False
        for j, other in enumerate(rows):
            if i == j:
                continue
            if (
                other["avg_calls_per_sample"] <= row["avg_calls_per_sample"] + 1e-12
                and other["accuracy"] >= row["accuracy"] - 1e-12
                and (
                    other["avg_calls_per_sample"] < row["avg_calls_per_sample"] - 1e-12
                    or other["accuracy"] > row["accuracy"] + 1e-12
                )
            ):
                dominated = True
                break
        row["is_pareto"] = not dominated

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)

    return rows


def build_risk_coverage_curve(
    failure_scores: np.ndarray,
    wrong: np.ndarray,
    *,
    label: str,
    coverage_grid: list[float] | None = None,
) -> dict[str, Any]:
    scores = np.asarray(failure_scores, dtype=np.float32)
    targets = np.asarray(wrong, dtype=np.int64)
    mask = np.isfinite(scores)
    scores = scores[mask]
    targets = targets[mask]
    if coverage_grid is None:
        coverage_grid = [round(v, 2) for v in np.linspace(0.1, 1.0, 10)]
    if scores.size == 0:
        return {"label": label, "coverage_points": []}

    order = np.argsort(scores)
    rows = []
    for coverage in coverage_grid:
        k = max(1, int(round(scores.size * float(coverage))))
        idx = order[:k]
        accuracy = float(1.0 - np.mean(targets[idx]))
        rows.append(
            {
                "coverage": float(coverage),
                "n": int(k),
                "accuracy": accuracy,
                "risk": float(1.0 - accuracy),
                "threshold": float(scores[idx[-1]]),
            }
        )
    return {"label": label, "coverage_points": rows}
