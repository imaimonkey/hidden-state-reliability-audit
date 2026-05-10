from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from provenance_gsm8k.src.analysis.router_models import build_scalar_stratified_folds
from provenance_gsm8k.src.utils.io import load_pickle, load_yaml, save_json
from provenance_gsm8k.src.utils.metrics import calibration_curve_points, expected_calibration_error

EPS = 1e-7
BINARY_LABELS = [0, 1]


def _fill_nan(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    for c in range(out.shape[1]):
        col = out[:, c]
        med = float(np.nanmedian(col)) if np.any(np.isfinite(col)) else 0.0
        col = np.nan_to_num(col, nan=med)
        out[:, c] = col
    return out


def _build_scalar_matrix(basis: dict[str, Any], keys: list[str]) -> tuple[np.ndarray, list[str]]:
    cols = []
    names = []
    for k in keys:
        if k in basis["scalars"]:
            cols.append(np.asarray(basis["scalars"][k], dtype=np.float32))
            names.append(k)
    if not cols:
        cols = [np.asarray(basis["scalars"]["s1_margin_final"], dtype=np.float32)]
        names = ["s1_margin_final"]
    X = np.stack(cols, axis=1)
    return X, names


def _label_hist(y: np.ndarray) -> dict[str, int]:
    yy = np.asarray(y, dtype=np.int64)
    if yy.size == 0:
        return {}
    keys, counts = np.unique(yy, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(keys, counts)}


def _safe_binary_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), EPS, 1.0 - EPS)
    yt = np.asarray(y_true, dtype=np.int64)
    return float(log_loss(yt, yp, labels=BINARY_LABELS))


def _positive_class_proba(model: LogisticRegression, x: np.ndarray) -> np.ndarray:
    prob = model.predict_proba(x)
    cls = list(model.classes_)
    if 1 in cls:
        return prob[:, cls.index(1)]
    return np.zeros(x.shape[0], dtype=np.float64)


def _constant_prob(y_train: np.ndarray, n: int) -> np.ndarray:
    if len(y_train) == 0:
        p = 0.5
    else:
        p = float(np.mean(np.asarray(y_train, dtype=np.float64)))
    p = float(np.clip(p, EPS, 1.0 - EPS))
    return np.full((n,), p, dtype=np.float64)


def _best_accuracy_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    yp = np.asarray(y_prob, dtype=np.float64)
    candidates = np.unique(np.concatenate([[0.0, 0.5, 1.0], np.round(yp, 8)]))
    best_threshold = 0.5
    best_accuracy = -1.0
    for threshold in candidates:
        accuracy = float(accuracy_score(y_true, (yp >= threshold).astype(int)))
        if accuracy > best_accuracy + 1e-12 or (
            abs(accuracy - best_accuracy) <= 1e-12 and abs(float(threshold) - 0.5) < abs(best_threshold - 0.5)
        ):
            best_threshold = float(threshold)
            best_accuracy = accuracy
    return float(best_threshold)


def _resolve_threshold(strategy: str, y_train: np.ndarray, y_prob_train: np.ndarray) -> float:
    mode = str(strategy).strip().lower()
    if mode in {"fixed", "fixed_0.5", "default"}:
        return 0.5
    if mode in {"train_optimal_accuracy", "train_best_accuracy"}:
        return _best_accuracy_threshold(y_train, y_prob_train)
    raise ValueError(f"Unsupported predictive.threshold_strategy={strategy!r}")


def _fit_binary_logreg(
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    seed: int,
) -> tuple[StandardScaler, LogisticRegression | None, np.ndarray, str]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    if len(np.unique(y_train)) >= 2:
        model = LogisticRegression(max_iter=800, class_weight="balanced", random_state=seed)
        model.fit(x_train_scaled, y_train)
        return scaler, model, _positive_class_proba(model, x_train_scaled), "logreg"
    const_train = _constant_prob(y_train, len(x_train))
    return scaler, None, const_train, "constant_fallback_single_label_train"


def _score_binary_logreg(
    scaler: StandardScaler,
    model: LogisticRegression | None,
    x_eval: np.ndarray,
    *,
    y_train: np.ndarray,
) -> np.ndarray:
    if model is None:
        return _constant_prob(y_train, len(x_eval))
    x_eval_scaled = scaler.transform(x_eval)
    return _positive_class_proba(model, x_eval_scaled)


def _metrics(y_true: np.ndarray, y_prob: np.ndarray, ece_bins: int, threshold: float | np.ndarray) -> dict[str, float]:
    thr = np.asarray(threshold, dtype=np.float64)
    if thr.ndim == 0:
        thr_eval = np.full(y_prob.shape, float(thr), dtype=np.float64)
        threshold_mean = float(thr)
        threshold_min = float(thr)
        threshold_max = float(thr)
    else:
        thr_eval = thr.reshape(-1)
        threshold_mean = float(np.mean(thr_eval))
        threshold_min = float(np.min(thr_eval))
        threshold_max = float(np.max(thr_eval))
    y_pred = (y_prob >= thr_eval).astype(int)
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.5
    try:
        ll = _safe_binary_log_loss(y_true, y_prob)
    except Exception:
        ll = 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": auc,
        "ece": float(expected_calibration_error(y_true, y_prob, n_bins=ece_bins)),
        "log_loss": ll,
        "threshold": threshold_mean,
        "threshold_min": threshold_min,
        "threshold_max": threshold_max,
    }


def _mean_metric_rows(rows: list[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = set().union(*(row.keys() for row in rows))
    out = {}
    for key in sorted(keys):
        values = [float(row[key]) for row in rows if key in row and row[key] is not None]
        if values:
            out[key] = float(np.mean(values))
    return out


def _bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int,
    seed: int,
    alpha: float = 0.05,
) -> dict[str, float | None]:
    xs = np.asarray(values, dtype=np.float64)
    xs = xs[np.isfinite(xs)]
    if xs.size == 0:
        return {
            "mean": None,
            "lower": None,
            "upper": None,
            "n_resamples": int(n_resamples),
            "alpha": float(alpha),
        }
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(max(1, int(n_resamples))):
        sample = rng.choice(xs, size=xs.size, replace=True)
        draws.append(float(np.mean(sample)))
    lower_q = float(alpha / 2.0)
    upper_q = float(1.0 - alpha / 2.0)
    return {
        "mean": float(np.mean(xs)),
        "lower": float(np.quantile(draws, lower_q)),
        "upper": float(np.quantile(draws, upper_q)),
        "n_resamples": int(n_resamples),
        "alpha": float(alpha),
    }


def run_predictive_models(basis: dict[str, Any], cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    pred_cfg = cfg["predictive"]
    scalar_keys = list(pred_cfg.get("scalar_keys", ["s1_margin_final", "s2_entropy_final"]))
    repeated_splits = max(1, int(pred_cfg.get("repeated_splits", 1)))
    split_seed_base = int(cfg.get("seed", 42)) + 13
    split_seed_stride = int(pred_cfg.get("split_seed_stride", 1))
    threshold_strategy = str(pred_cfg.get("threshold_strategy", "fixed_0.5"))
    bootstrap_resamples = int(pred_cfg.get("bootstrap_resamples", 1000))
    crossfit_folds = int(pred_cfg.get("crossfit_folds", 4))

    Xs, used_scalar_keys = _build_scalar_matrix(basis, scalar_keys)
    Xs = _fill_nan(Xs)
    y = np.asarray(basis["correct"], dtype=np.int64)

    pi = np.asarray(basis["pca"]["coords"], dtype=np.float32)
    Xsp = np.concatenate([Xs, pi], axis=1)

    split_scalar_key = used_scalar_keys[0]
    split_scalar_values = np.asarray(basis["scalars"][split_scalar_key], dtype=np.float32)
    split_nan_fill = float(np.nanmedian(split_scalar_values)) if np.any(np.isfinite(split_scalar_values)) else 0.0
    split_scalar_values = np.nan_to_num(split_scalar_values, nan=split_nan_fill)

    ece_bins = int(pred_cfg.get("ece_bins", 15))
    split_rows = []
    metric_rows_s = []
    metric_rows_sp = []
    improvement_rows = []
    predictor_modes: set[str] = set()
    split_meta_primary = None
    label_hist_primary = None
    bin_rows = []
    curve_s = None
    curve_sp = None
    sweep_rows = []

    for split_index in range(repeated_splits):
        split_seed = split_seed_base + split_index * split_seed_stride
        fold_ids, split_meta = build_scalar_stratified_folds(
            scalar_values=split_scalar_values,
            y=y,
            n_folds=crossfit_folds,
            n_bins=int(pred_cfg.get("split_bins", 20)),
            seed=split_seed,
        )

        oof_prob_s = np.full((len(y),), np.nan, dtype=np.float64)
        oof_prob_sp = np.full((len(y),), np.nan, dtype=np.float64)
        oof_threshold_s = np.full((len(y),), np.nan, dtype=np.float64)
        oof_threshold_sp = np.full((len(y),), np.nan, dtype=np.float64)
        fold_rows = []

        for assignment in split_meta["assignments"]:
            eval_fold = int(assignment["eval_fold"])
            calibration_fold = int(assignment["calibration_fold"])
            eval_idx = np.where(fold_ids == eval_fold)[0]
            calib_idx = np.where(fold_ids == calibration_fold)[0]
            train_idx = np.where(np.isin(fold_ids, np.asarray(assignment["train_folds"], dtype=np.int64)))[0]

            if eval_idx.size == 0 or train_idx.size == 0:
                continue

            s_scaler, s_model, prob_s_train, predictor_mode_s = _fit_binary_logreg(
                Xs[train_idx],
                y[train_idx],
                seed=int(cfg.get("seed", 42)) + split_index * 17 + eval_fold,
            )
            prob_s_calib = _score_binary_logreg(
                s_scaler,
                s_model,
                Xs[calib_idx] if calib_idx.size else Xs[train_idx],
                y_train=y[train_idx],
            )
            prob_s_eval = _score_binary_logreg(s_scaler, s_model, Xs[eval_idx], y_train=y[train_idx])

            sp_scaler, sp_model, prob_sp_train, predictor_mode_sp = _fit_binary_logreg(
                Xsp[train_idx],
                y[train_idx],
                seed=int(cfg.get("seed", 42)) + split_index * 17 + 100 + eval_fold,
            )
            prob_sp_calib = _score_binary_logreg(
                sp_scaler,
                sp_model,
                Xsp[calib_idx] if calib_idx.size else Xsp[train_idx],
                y_train=y[train_idx],
            )
            prob_sp_eval = _score_binary_logreg(sp_scaler, sp_model, Xsp[eval_idx], y_train=y[train_idx])

            predictor_modes.update({predictor_mode_s, predictor_mode_sp})
            calib_y = y[calib_idx] if calib_idx.size else y[train_idx]
            prob_s_calib_resolved = prob_s_calib if calib_idx.size else prob_s_train
            prob_sp_calib_resolved = prob_sp_calib if calib_idx.size else prob_sp_train
            threshold_s = _resolve_threshold(threshold_strategy, calib_y, prob_s_calib_resolved)
            threshold_sp = _resolve_threshold(threshold_strategy, calib_y, prob_sp_calib_resolved)

            oof_prob_s[eval_idx] = prob_s_eval
            oof_prob_sp[eval_idx] = prob_sp_eval
            oof_threshold_s[eval_idx] = float(threshold_s)
            oof_threshold_sp[eval_idx] = float(threshold_sp)

            fold_rows.append(
                {
                    "eval_fold": eval_fold,
                    "calibration_fold": calibration_fold,
                    "n_train": int(train_idx.size),
                    "n_calibration": int(calib_idx.size),
                    "n_eval": int(eval_idx.size),
                    "thresholds": {
                        "M_s": float(threshold_s),
                        "M_s_plus_pi": float(threshold_sp),
                    },
                    "M_s": _metrics(y[eval_idx], prob_s_eval, ece_bins, threshold=threshold_s),
                    "M_s_plus_pi": _metrics(y[eval_idx], prob_sp_eval, ece_bins, threshold=threshold_sp),
                }
            )

        valid_mask = np.isfinite(oof_prob_s) & np.isfinite(oof_prob_sp)
        valid_idx = np.where(valid_mask)[0]
        test_y = y[valid_idx]
        m_s_metrics = _metrics(test_y, oof_prob_s[valid_idx], ece_bins, threshold=oof_threshold_s[valid_idx])
        m_sp_metrics = _metrics(test_y, oof_prob_sp[valid_idx], ece_bins, threshold=oof_threshold_sp[valid_idx])
        improvement = {
            "auc_gain": float(m_sp_metrics["auc"] - m_s_metrics["auc"]),
            "accuracy_gain": float(m_sp_metrics["accuracy"] - m_s_metrics["accuracy"]),
            "ece_gain": float(m_s_metrics["ece"] - m_sp_metrics["ece"]),
            "log_loss_gain": float(m_s_metrics["log_loss"] - m_sp_metrics["log_loss"]),
        }

        metric_rows_s.append(m_s_metrics)
        metric_rows_sp.append(m_sp_metrics)
        improvement_rows.append(improvement)
        split_rows.append(
            {
                "split_index": int(split_index),
                "split_seed": int(split_seed),
                "n_eval": int(valid_idx.size),
                "n_folds": int(crossfit_folds),
                "label_hist_eval": _label_hist(test_y),
                "thresholds": {
                    "M_s": float(np.nanmean(oof_threshold_s[valid_idx])) if valid_idx.size else 0.5,
                    "M_s_plus_pi": float(np.nanmean(oof_threshold_sp[valid_idx])) if valid_idx.size else 0.5,
                },
                "M_s": m_s_metrics,
                "M_s_plus_pi": m_sp_metrics,
                "improvement": improvement,
                "folds": fold_rows,
            }
        )
        sweep_rows.append(
            {
                "split_index": int(split_index),
                "split_seed": int(split_seed),
                "scalar_auc": float(m_s_metrics["auc"]),
                "scalar_plus_provenance_auc": float(m_sp_metrics["auc"]),
                "scalar_accuracy": float(m_s_metrics["accuracy"]),
                "scalar_plus_provenance_accuracy": float(m_sp_metrics["accuracy"]),
                "scalar_ece": float(m_s_metrics["ece"]),
                "scalar_plus_provenance_ece": float(m_sp_metrics["ece"]),
                "scalar_log_loss": float(m_s_metrics["log_loss"]),
                "scalar_plus_provenance_log_loss": float(m_sp_metrics["log_loss"]),
                "auc_gain": float(improvement["auc_gain"]),
                "accuracy_gain": float(improvement["accuracy_gain"]),
                "ece_gain": float(improvement["ece_gain"]),
                "log_loss_gain": float(improvement["log_loss_gain"]),
                "threshold_scalar": float(threshold_s),
                "threshold_scalar_plus_provenance": float(threshold_sp),
            }
        )

        if split_index == 0:
            split_meta_primary = split_meta
            label_hist_primary = {
                "all": _label_hist(y),
                "eval": _label_hist(test_y),
            }

            # Same-scalar subset improvement on the first repeated OOF prediction bundle.
            bin_edges = np.quantile(split_scalar_values[valid_idx], np.linspace(0, 1, 11))[1:-1]
            test_bucket = np.digitize(split_scalar_values[valid_idx], bin_edges)
            test_bins = np.unique(test_bucket)
            for b in test_bins:
                idx_local = np.where(test_bucket == b)[0]
                if len(idx_local) < 20:
                    continue
                yy = test_y[idx_local]
                bin_rows.append(
                    {
                        "bin": int(b),
                        "n": int(len(idx_local)),
                        "acc_m_s": float(
                            accuracy_score(
                                yy,
                                (
                                    oof_prob_s[valid_idx][idx_local]
                                    >= oof_threshold_s[valid_idx][idx_local]
                                ).astype(int),
                            )
                        ),
                        "acc_m_s_plus_pi": float(
                            accuracy_score(
                                yy,
                                (
                                    oof_prob_sp[valid_idx][idx_local]
                                    >= oof_threshold_sp[valid_idx][idx_local]
                                ).astype(int),
                            )
                        ),
                        "logloss_m_s": _safe_binary_log_loss(yy, oof_prob_s[valid_idx][idx_local]),
                        "logloss_m_s_plus_pi": _safe_binary_log_loss(yy, oof_prob_sp[valid_idx][idx_local]),
                    }
                )

            curve_s = calibration_curve_points(test_y, oof_prob_s[valid_idx], n_bins=ece_bins)
            curve_sp = calibration_curve_points(test_y, oof_prob_sp[valid_idx], n_bins=ece_bins)

    m_s_metrics = _mean_metric_rows(metric_rows_s)
    m_sp_metrics = _mean_metric_rows(metric_rows_sp)
    improvement = _mean_metric_rows(improvement_rows)
    auc_gains = [float(row["auc_gain"]) for row in sweep_rows]
    accuracy_gains = [float(row["accuracy_gain"]) for row in sweep_rows]
    ece_gains = [float(row["ece_gain"]) for row in sweep_rows]
    log_loss_gains = [float(row["log_loss_gain"]) for row in sweep_rows]
    worst_split = None
    if sweep_rows:
        worst_split = min(
            sweep_rows,
            key=lambda row: (float(row["auc_gain"]), float(row["accuracy_gain"]), int(row["split_index"])),
        )
    bootstrap = {
        "auc_gain": _bootstrap_mean_ci(
            auc_gains,
            n_resamples=bootstrap_resamples,
            seed=int(cfg.get("seed", 42)) + 401,
        ),
        "accuracy_gain": _bootstrap_mean_ci(
            accuracy_gains,
            n_resamples=bootstrap_resamples,
            seed=int(cfg.get("seed", 42)) + 402,
        ),
        "ece_gain": _bootstrap_mean_ci(
            ece_gains,
            n_resamples=bootstrap_resamples,
            seed=int(cfg.get("seed", 42)) + 403,
        ),
        "log_loss_gain": _bootstrap_mean_ci(
            log_loss_gains,
            n_resamples=bootstrap_resamples,
            seed=int(cfg.get("seed", 42)) + 404,
        ),
    }

    # Calibration curve plot.
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    if curve_s is not None and curve_sp is not None:
        plt.figure(figsize=(6, 5))
        plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
        plt.plot(curve_s["confidence"], curve_s["accuracy"], marker="o", label="M_s")
        plt.plot(curve_sp["confidence"], curve_sp["accuracy"], marker="o", label="M_s+pi")
        plt.xlabel("Predicted confidence")
        plt.ylabel("Empirical accuracy")
        plt.title("Calibration Curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "figure3_calibration_curve.png", dpi=160)
        plt.close()

    result = {
        "scalar_keys": used_scalar_keys,
        "evaluation": {
            "aggregation": "mean_over_repeated_crossfit_oof",
            "repeated_splits": int(repeated_splits),
            "split_seed_base": int(split_seed_base),
            "split_seed_stride": int(split_seed_stride),
            "threshold_strategy": threshold_strategy,
            "crossfit_folds": int(crossfit_folds),
        },
        "split_meta": split_meta_primary,
        "label_hist": label_hist_primary or {
            "all": _label_hist(y),
            "eval": {},
        },
        "predictor_mode": sorted(predictor_modes)[0] if len(predictor_modes) == 1 else "mixed",
        "predictor_modes": sorted(predictor_modes),
        "M_s": m_s_metrics,
        "M_s_plus_pi": m_sp_metrics,
        "within_scalar_bin": bin_rows,
        "improvement": improvement,
        "improvement_lower_bounds": {
            "auc_gain": bootstrap["auc_gain"]["lower"],
            "accuracy_gain": bootstrap["accuracy_gain"]["lower"],
            "ece_gain": bootstrap["ece_gain"]["lower"],
            "log_loss_gain": bootstrap["log_loss_gain"]["lower"],
        },
        "splits": split_rows,
        "worst_split": worst_split,
        "bootstrap": bootstrap,
    }

    save_json(run_dir / "predictive_models.json", result)
    save_json(
        run_dir / "predictive_sweep.json",
        {
            "scalar_keys": used_scalar_keys,
            "aggregation": "per_split",
            "rows": sweep_rows,
            "worst_split": worst_split,
        },
    )
    save_json(run_dir / "predictive_bootstrap.json", bootstrap)
    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--basis-path", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_dir = Path(args.run_dir)
    basis = load_pickle(Path(args.basis_path) if args.basis_path else run_dir / "basis.pkl")
    run_predictive_models(basis, cfg, run_dir)


if __name__ == "__main__":
    main()
