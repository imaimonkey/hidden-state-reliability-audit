from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from provenance_gsm8k.src.decompose.pca_basis import build_hidden_matrix
from provenance_gsm8k.src.utils.io import load_pickle, load_yaml, save_json, save_pickle


def quantile_bin_assign(values: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    q = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(values, q)
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.zeros_like(values, dtype=int), edges
    bins = np.digitize(values, edges[1:-1], right=False)
    return bins.astype(int), edges


def _label_hist(labels: np.ndarray) -> dict[str, int]:
    arr = np.asarray(labels, dtype=np.int64)
    if arr.size == 0:
        return {}
    keys, counts = np.unique(arr, return_counts=True)
    return {str(int(k)): int(v) for k, v in zip(keys, counts)}


def _ensure_split_label_coverage(train_idx: np.ndarray, test_idx: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train = np.asarray(train_idx, dtype=int).copy()
    test = np.asarray(test_idx, dtype=int).copy()
    labels = np.asarray(y, dtype=np.int64)
    classes = np.unique(labels)
    if len(classes) <= 1:
        return train, test

    for cls in classes:
        if np.any(labels[train] == cls):
            continue
        cands = test[labels[test] == cls]
        if len(cands) == 0:
            continue
        moved = int(cands[0])
        train = np.append(train, moved)
        test = test[test != moved]

    for cls in classes:
        if np.any(labels[test] == cls):
            continue
        cands = train[labels[train] == cls]
        if len(cands) <= 1:
            continue
        moved = int(cands[0])
        test = np.append(test, moved)
        train = train[train != moved]

    if len(train) == 0 and len(test) > 1:
        train = np.asarray([int(test[0])], dtype=int)
        test = test[1:]
    if len(test) == 0 and len(train) > 1:
        test = np.asarray([int(train[-1])], dtype=int)
        train = train[:-1]

    train = np.asarray(sorted(set(train.tolist())), dtype=int)
    test = np.asarray(sorted(set(test.tolist())), dtype=int)
    return train, test


def scalar_bin_stratified_split(
    scalar_values: np.ndarray,
    y: np.ndarray,
    test_size: float,
    n_bins: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    bins, edges = quantile_bin_assign(scalar_values, n_bins=n_bins)

    train_idx = []
    test_idx = []
    details = {}

    for b in sorted(np.unique(bins)):
        idx = np.where(bins == b)[0]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_size))
        n_test = max(1 if len(idx) > 1 else 0, n_test)
        n_test = min(n_test, len(idx) - 1 if len(idx) > 1 else 0)
        test_local = idx[:n_test]
        train_local = idx[n_test:]
        if len(train_local) == 0 and len(test_local) > 0:
            train_local = test_local[:1]
            test_local = test_local[1:]

        train_idx.extend(train_local.tolist())
        test_idx.extend(test_local.tolist())
        details[str(int(b))] = {
            "n": int(len(idx)),
            "n_train": int(len(train_local)),
            "n_test": int(len(test_local)),
            "pos_rate": float(np.mean(y[idx])) if len(idx) > 0 else 0.0,
        }

    train_idx = np.asarray(sorted(set(train_idx)), dtype=int)
    test_idx = np.asarray(sorted(set(test_idx)), dtype=int)

    # Fallback when split degenerates.
    if len(test_idx) < 8 or len(train_idx) < 8:
        all_idx = np.arange(len(y))
        rng.shuffle(all_idx)
        n_test = max(8, int(round(len(y) * test_size)))
        n_test = min(max(1, n_test), len(y) - 1)
        test_idx = np.sort(all_idx[:n_test])
        train_idx = np.sort(all_idx[n_test:])

    train_idx, test_idx = _ensure_split_label_coverage(train_idx, test_idx, y)

    meta = {
        "n_bins": int(n_bins),
        "edges": edges.astype(float).tolist(),
        "bin_stats": details,
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "label_hist_all": _label_hist(y),
        "label_hist_train": _label_hist(y[train_idx]),
        "label_hist_test": _label_hist(y[test_idx]),
    }
    return train_idx, test_idx, meta


def run_supervised(raw_payload: dict[str, Any], basis: dict[str, Any], cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    anchor = basis["meta"]["anchor"]
    layers = basis["meta"]["layers"]
    H, sample_ids, correct, error_type, scalars, _ = build_hidden_matrix(raw_payload, anchor=anchor, layer_keys=layers)

    target_name = cfg["decompose"].get("supervised_target", "correct")
    if target_name == "correct":
        y = correct.astype(int)
    else:
        # Fallback: binary wrong-vs-right if unsupported multi-class target requested.
        y = correct.astype(int)
        target_name = "correct"

    scalar_key = cfg["decompose"].get("scalar_key_for_split", "s1_margin_final")
    if scalar_key not in scalars:
        scalar_key = "s1_margin_final"
    s = np.asarray(scalars[scalar_key], dtype=np.float32)
    nan_fill = float(np.nanmedian(s)) if np.any(np.isfinite(s)) else 0.0
    s = np.nan_to_num(s, nan=nan_fill)

    train_idx, test_idx, split_meta = scalar_bin_stratified_split(
        scalar_values=s,
        y=y,
        test_size=float(cfg["decompose"].get("test_size", 0.25)),
        n_bins=int(cfg["decompose"].get("split_bins", 20)),
        seed=int(cfg.get("seed", 42)),
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(H[train_idx])
    X_test = scaler.transform(H[test_idx])

    train_y = y[train_idx]
    if len(np.unique(train_y)) >= 2:
        clf = LogisticRegression(max_iter=800, class_weight="balanced", random_state=int(cfg.get("seed", 42)))
        clf.fit(X_train, train_y)
        test_prob = clf.predict_proba(X_test)[:, 1]
        X_all = scaler.transform(H)
        sup_score = clf.decision_function(X_all).astype(np.float32)
        coef = clf.coef_.astype(np.float32)
        intercept = clf.intercept_.astype(np.float32)
        model_mode = "logreg"
    else:
        p = float(np.mean(train_y)) if len(train_y) > 0 else 0.5
        p = float(np.clip(p, 1e-7, 1.0 - 1e-7))
        test_prob = np.full((len(test_idx),), p, dtype=np.float32)
        base_logit = float(np.log(p / (1.0 - p)))
        sup_score = np.full((len(y),), base_logit, dtype=np.float32)
        coef = np.zeros((1, H.shape[1]), dtype=np.float32)
        intercept = np.asarray([base_logit], dtype=np.float32)
        model_mode = "constant_fallback_single_label_train"

    test_pred = (test_prob >= 0.5).astype(int)

    try:
        auc = float(roc_auc_score(y[test_idx], test_prob))
    except Exception:
        auc = 0.5

    acc = float(accuracy_score(y[test_idx], test_pred))

    basis["supervised"] = {
        "target": target_name,
        "model_mode": model_mode,
        "scalar_key_for_split": scalar_key,
        "split": split_meta,
        "train_indices": train_idx.astype(int).tolist(),
        "test_indices": test_idx.astype(int).tolist(),
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
        "coef": coef,
        "intercept": intercept,
        "pi_sup": sup_score,
        "test_metrics": {
            "accuracy": acc,
            "auc": auc,
        },
        "sample_ids": sample_ids,
    }

    save_pickle(run_dir / "basis.pkl", basis)
    save_json(
        run_dir / "supervised_summary.json",
        {
            "target": target_name,
            "scalar_key_for_split": scalar_key,
            "test_accuracy": acc,
            "test_auc": auc,
            "n_train": split_meta["n_train"],
            "n_test": split_meta["n_test"],
        },
    )
    print(f"[sup] saved {run_dir / 'basis.pkl'}")
    return basis


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--raw-path", default=None)
    ap.add_argument("--basis-path", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_dir = Path(args.run_dir)

    raw_path = Path(args.raw_path) if args.raw_path else run_dir / "raw.pkl"
    basis_path = Path(args.basis_path) if args.basis_path else run_dir / "basis.pkl"

    raw_payload = load_pickle(raw_path)
    basis = load_pickle(basis_path)
    run_supervised(raw_payload, basis, cfg, run_dir)


if __name__ == "__main__":
    main()
