from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from provenance_gsm8k.src.utils.io import load_pickle, load_yaml, save_json, save_pickle


def build_hidden_matrix(
    raw_payload: dict[str, Any],
    anchor: str = "final",
    layer_keys: list[str] | None = None,
) -> tuple[np.ndarray, list[int], np.ndarray, list[str], dict[str, np.ndarray], list[str]]:
    records = raw_payload["records"]
    if not records:
        raise RuntimeError("raw payload has no records")

    if layer_keys is None:
        first_hidden = records[0]["anchors"][anchor]["hidden"]
        layer_keys = sorted(first_hidden.keys(), key=lambda x: int(x.split("_")[-1]))

    feats = []
    sample_ids = []
    correct = []
    error_type = []
    scalars: dict[str, list[float]] = {}

    for rec in records:
        hidden = rec["anchors"][anchor]["hidden"]
        vecs = []
        for lk in layer_keys:
            arr = hidden.get(lk)
            if arr is None:
                raise RuntimeError(f"Missing hidden key: {lk}")
            vecs.append(np.asarray(arr, dtype=np.float32))
        feats.append(np.concatenate(vecs, axis=0))
        sample_ids.append(int(rec["sample_id"]))
        correct.append(1 if rec["correct"] else 0)
        error_type.append(rec.get("error_type", "E4_other"))

        for k, v in rec.get("scalars", {}).items():
            if k not in scalars:
                scalars[k] = []
            scalars[k].append(np.nan if v is None else float(v))

    H = np.stack(feats, axis=0)
    scalar_np = {k: np.asarray(v, dtype=np.float32) for k, v in scalars.items()}
    return H, sample_ids, np.asarray(correct, dtype=np.int64), error_type, scalar_np, layer_keys


def _nan_fill_columns(x: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    if out.ndim != 2:
        raise ValueError("Expected 2D array")
    for col_idx in range(out.shape[1]):
        col = out[:, col_idx]
        finite = np.isfinite(col)
        fill = float(np.nanmedian(col[finite])) if np.any(finite) else 0.0
        out[:, col_idx] = np.nan_to_num(col, nan=fill, posinf=fill, neginf=fill)
    return out


def build_scalar_design_matrix(
    scalars: dict[str, np.ndarray],
    *,
    scalar_keys: list[str],
    include_quadratic: bool,
    include_interactions: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    cols = []
    base_feature_names = []
    for key in scalar_keys:
        if key not in scalars:
            continue
        cols.append(np.asarray(scalars[key], dtype=np.float32))
        base_feature_names.append(str(key))
    if not cols:
        return np.ones((0, 0), dtype=np.float32), {
            "enabled": False,
            "reason": "no_scalar_keys_found",
            "scalar_keys": list(scalar_keys),
            "feature_names": [],
        }

    x = _nan_fill_columns(np.stack(cols, axis=1))
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    z = (x - mean) / scale

    feature_cols = []
    feature_names = []
    for idx, key in enumerate(base_feature_names):
        feature_cols.append(z[:, idx : idx + 1])
        feature_names.append(str(key))
    if include_quadratic:
        for idx, key in enumerate(base_feature_names):
            feature_cols.append((z[:, idx : idx + 1] ** 2).astype(np.float32))
            feature_names.append(f"{key}^2")
    if include_interactions and len(base_feature_names) >= 2:
        for left in range(len(base_feature_names)):
            for right in range(left + 1, len(base_feature_names)):
                feature_cols.append((z[:, left : left + 1] * z[:, right : right + 1]).astype(np.float32))
                feature_names.append(f"{base_feature_names[left]}*{base_feature_names[right]}")

    features = np.concatenate(feature_cols, axis=1).astype(np.float32) if feature_cols else np.zeros((len(x), 0), dtype=np.float32)
    intercept = np.ones((features.shape[0], 1), dtype=np.float32)
    design = np.concatenate([intercept, features], axis=1)
    return design, {
        "enabled": True,
        "scalar_keys": list(base_feature_names),
        "base_mean": mean.astype(np.float32),
        "base_scale": scale.astype(np.float32),
        "feature_names": ["intercept"] + feature_names,
    }


def residualize_hidden_by_scalars(
    H: np.ndarray,
    scalars: dict[str, np.ndarray],
    *,
    scalar_keys: list[str],
    include_quadratic: bool,
    include_interactions: bool,
    l2: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    design, meta = build_scalar_design_matrix(
        scalars,
        scalar_keys=scalar_keys,
        include_quadratic=include_quadratic,
        include_interactions=include_interactions,
    )
    if not bool(meta.get("enabled")) or design.size == 0:
        return np.asarray(H, dtype=np.float32), meta

    hh = np.asarray(H, dtype=np.float32)
    gram = design.T @ design
    if float(l2) > 0.0:
        ridge = np.eye(gram.shape[0], dtype=np.float32) * float(l2)
        ridge[0, 0] = 0.0
        gram = gram + ridge
    coef = np.linalg.solve(gram, design.T @ hh).astype(np.float32)
    projection = design @ coef
    residual = (hh - projection).astype(np.float32)

    centered = hh - hh.mean(axis=0, keepdims=True)
    total_ss = float(np.sum(centered * centered))
    resid_centered = residual - residual.mean(axis=0, keepdims=True)
    residual_ss = float(np.sum(resid_centered * resid_centered))
    r2_total = 0.0 if total_ss <= 1e-8 else float(1.0 - residual_ss / total_ss)

    scalar_projection_energy = np.sum(projection * projection, axis=1)
    residual_energy = np.sum(residual * residual, axis=1)
    meta = {
        **meta,
        "projection_coef": coef,
        "projection_mean_energy": float(np.mean(scalar_projection_energy)),
        "residual_mean_energy": float(np.mean(residual_energy)),
        "scalar_explained_variance_r2_total": float(r2_total),
        "l2": float(l2),
    }
    return residual, meta


def fit_pca(H: np.ndarray, k: int, standardize: bool = True) -> dict[str, Any]:
    mu = H.mean(axis=0)
    if standardize:
        std = H.std(axis=0)
        std[std < 1e-6] = 1.0
    else:
        std = np.ones_like(mu)

    X = (H - mu) / std
    _, _, vt = np.linalg.svd(X, full_matrices=False)
    k_eff = int(min(k, vt.shape[0]))
    components = vt[:k_eff].T  # [d, k]
    coords = X @ components
    recon = coords @ components.T
    resid = X - recon
    e_perp = np.sum(resid * resid, axis=1)

    return {
        "k": int(k_eff),
        "mean": mu.astype(np.float32),
        "std": std.astype(np.float32),
        "components": components.astype(np.float32),
        "coords": coords.astype(np.float32),
        "e_perp": e_perp.astype(np.float32),
    }


def run_pca(raw_payload: dict[str, Any], cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    anchor = cfg["decompose"].get("anchor", "final")
    H, sample_ids, correct, error_type, scalars, layer_keys = build_hidden_matrix(raw_payload, anchor=anchor)

    decompose_cfg = cfg.get("decompose", {}) or {}
    pca_mode = str(decompose_cfg.get("pca_mode", "standard")).strip().lower()
    residualization_meta = {
        "enabled": False,
        "mode": pca_mode,
    }
    H_for_pca = np.asarray(H, dtype=np.float32)
    if pca_mode in {"scalar_residualized", "residualized", "residualized_pca"}:
        residual_keys = list(
            decompose_cfg.get(
                "residualize_scalar_keys",
                ["s1_margin_final", "s2_entropy_final", "s3_answer_prob_final"],
            )
        )
        H_for_pca, residualization_meta = residualize_hidden_by_scalars(
            H,
            scalars,
            scalar_keys=residual_keys,
            include_quadratic=bool(decompose_cfg.get("residualize_include_quadratic", True)),
            include_interactions=bool(decompose_cfg.get("residualize_include_interactions", True)),
            l2=float(decompose_cfg.get("residualize_l2", 1e-4)),
        )
        residualization_meta["enabled"] = bool(residualization_meta.get("enabled", False))
        residualization_meta["mode"] = pca_mode

    pca = fit_pca(
        H=H_for_pca,
        k=int(decompose_cfg.get("pca_k", 16)),
        standardize=bool(decompose_cfg.get("pca_standardize", True)),
    )
    pca["residualization"] = residualization_meta

    basis = {
        "meta": {
            "anchor": anchor,
            "layers": layer_keys,
            "feature_dim": int(H.shape[1]),
            "n_samples": int(H.shape[0]),
        },
        "sample_ids": sample_ids,
        "correct": correct,
        "error_type": error_type,
        "scalars": scalars,
        "pca": pca,
    }

    save_pickle(run_dir / "basis.pkl", basis)
    save_json(
        run_dir / "pca_summary.json",
        {
            "anchor": anchor,
            "layers": layer_keys,
            "feature_dim": int(H.shape[1]),
            "n_samples": int(H.shape[0]),
            "pca_k": int(pca["k"]),
            "mean_e_perp": float(np.mean(pca["e_perp"])),
            "pca_mode": pca_mode,
            "residualization": {
                k: (v.astype(float).tolist() if isinstance(v, np.ndarray) else v)
                for k, v in residualization_meta.items()
                if k != "projection_coef"
            },
        },
    )
    print(f"[pca] saved {run_dir / 'basis.pkl'}")
    return basis


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--raw-path", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_dir = Path(args.run_dir)
    raw_path = Path(args.raw_path) if args.raw_path else run_dir / "raw.pkl"
    raw_payload = load_pickle(raw_path)
    run_pca(raw_payload, cfg, run_dir)


if __name__ == "__main__":
    main()
