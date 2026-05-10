from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans

from provenance_gsm8k.src.match.binning import adaptive_quantile_binning
from provenance_gsm8k.src.utils.io import load_pickle, load_yaml, save_json


def _pi_matrix(basis: dict[str, Any], pi_source: str) -> np.ndarray:
    src = (pi_source or "pca").strip().lower()
    if src == "sup":
        if "supervised" not in basis:
            raise RuntimeError("supervised basis not found")
        return np.asarray(basis["supervised"]["pi_sup"], dtype=np.float32).reshape(-1, 1)
    return np.asarray(basis["pca"]["coords"], dtype=np.float32)


def _delta_acc(y: np.ndarray, c: np.ndarray) -> float:
    accs = []
    for k in np.unique(c):
        m = c == k
        if np.sum(m) == 0:
            continue
        accs.append(float(np.mean(y[m])))
    if len(accs) < 2:
        return 0.0
    return float(max(accs) - min(accs))


def _bootstrap_delta_ci(y: np.ndarray, c: np.ndarray, iters: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    if len(y) < 4:
        return (0.0, 0.0)
    vals = []
    for _ in range(iters):
        idx = rng.integers(0, len(y), len(y))
        vals.append(_delta_acc(y[idx], c[idx]))
    return (float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975)))


def _permutation_pvalue(y: np.ndarray, c: np.ndarray, obs: float, iters: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    if len(y) < 4:
        return 1.0
    cnt = 1
    for _ in range(iters):
        yp = rng.permutation(y)
        if _delta_acc(yp, c) >= obs:
            cnt += 1
    return float(cnt / (iters + 1))


def run_within_bin(raw_payload: dict[str, Any], basis: dict[str, Any], cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    analysis_cfg = cfg["analysis"]
    y = np.asarray(basis["correct"], dtype=np.int64)
    pi = _pi_matrix(basis, analysis_cfg.get("pi_source", "pca"))
    pi_for_cluster = pi[:, : min(8, pi.shape[1])]
    sample_ids = np.asarray(basis["sample_ids"], dtype=np.int64)
    error_types = np.asarray(basis["error_type"])

    raw_by_id = {int(r["sample_id"]): r for r in raw_payload["records"]}

    scalar_results = {}
    representative_scatter = None
    representative_scalar = None

    for scalar_key in analysis_cfg.get("scalar_keys", ["s1_margin_final"]):
        if scalar_key not in basis["scalars"]:
            continue
        values = np.asarray(basis["scalars"][scalar_key], dtype=np.float32)
        nan_fill = float(np.nanmedian(values)) if np.any(np.isfinite(values)) else 0.0
        values = np.nan_to_num(values, nan=nan_fill)

        bin_info = adaptive_quantile_binning(
            values,
            target_bins=int(analysis_cfg.get("quantile_bins", 60)),
            min_bin_size=int(analysis_cfg.get("min_bin_size", 20)),
        )
        bins = bin_info["bins"]

        bin_rows = []
        deltas = []

        for b in sorted(np.unique(bins)):
            idx = np.where(bins == b)[0]
            if len(idx) < int(analysis_cfg.get("min_bin_size", 20)):
                continue

            k = int(analysis_cfg.get("cluster_k", 3))
            k = min(k, max(2, len(idx) // max(5, int(analysis_cfg.get("min_bin_size", 20) // 2))))
            if k < 2:
                continue

            x_bin = pi_for_cluster[idx]
            km = KMeans(n_clusters=k, random_state=int(cfg.get("seed", 42)), n_init=10)
            c = km.fit_predict(x_bin)

            obs_delta = _delta_acc(y[idx], c)
            lo, hi = _bootstrap_delta_ci(
                y[idx],
                c,
                iters=int(analysis_cfg.get("bootstrap_iters", 300)),
                seed=int(cfg.get("seed", 42)) + int(b),
            )
            pval = _permutation_pvalue(
                y[idx],
                c,
                obs=obs_delta,
                iters=int(analysis_cfg.get("permutation_iters", 300)),
                seed=int(cfg.get("seed", 42)) + 97 + int(b),
            )

            cluster_stats = []
            for cid in sorted(np.unique(c)):
                m = c == cid
                et_counts = {}
                for et in np.unique(error_types[idx][m]):
                    et_counts[str(et)] = int(np.sum(error_types[idx][m] == et))
                cluster_stats.append(
                    {
                        "cluster": int(cid),
                        "n": int(np.sum(m)),
                        "acc": float(np.mean(y[idx][m])),
                        "error_type_counts": et_counts,
                    }
                )

            row = {
                "bin": int(b),
                "n": int(len(idx)),
                "scalar_min": float(values[idx].min()),
                "scalar_max": float(values[idx].max()),
                "scalar_mean": float(values[idx].mean()),
                "delta_acc": float(obs_delta),
                "delta_acc_ci95": [float(lo), float(hi)],
                "permutation_p": float(pval),
                "cluster_stats": cluster_stats,
                "sample_ids": sample_ids[idx].astype(int).tolist(),
            }
            bin_rows.append(row)
            deltas.append(obs_delta)

            if representative_scatter is None or obs_delta > representative_scatter["delta_acc"]:
                representative_scatter = {
                    "scalar_key": scalar_key,
                    "delta_acc": float(obs_delta),
                    "x": pi[idx, 0].astype(float).tolist(),
                    "y": (pi[idx, 1] if pi.shape[1] > 1 else np.zeros(len(idx))).astype(float).tolist(),
                    "correct": y[idx].astype(int).tolist(),
                    "cluster": c.astype(int).tolist(),
                    "bin": int(b),
                }
                representative_scalar = scalar_key

        if deltas:
            delta_arr = np.asarray(deltas, dtype=np.float32)
            summary = {
                "num_bins": int(len(bin_rows)),
                "delta_acc_mean": float(np.mean(delta_arr)),
                "delta_acc_median": float(np.median(delta_arr)),
                "delta_acc_p90": float(np.quantile(delta_arr, 0.90)),
                "delta_acc_max": float(np.max(delta_arr)),
            }
        else:
            summary = {
                "num_bins": 0,
                "delta_acc_mean": 0.0,
                "delta_acc_median": 0.0,
                "delta_acc_p90": 0.0,
                "delta_acc_max": 0.0,
            }

        # top examples for same-scalar different outcomes
        top_examples = []
        sorted_bins = sorted(bin_rows, key=lambda r: r["delta_acc"], reverse=True)[: int(analysis_cfg.get("top_bin_examples", 5))]
        for br in sorted_bins:
            sid_list = br["sample_ids"]
            cands = [raw_by_id.get(int(sid)) for sid in sid_list if int(sid) in raw_by_id]
            cands = [c for c in cands if c is not None]
            correct_cands = [c for c in cands if c.get("correct")]
            wrong_cands = [c for c in cands if not c.get("correct")]
            if not correct_cands or not wrong_cands:
                continue
            a = correct_cands[0]
            b = wrong_cands[0]
            top_examples.append(
                {
                    "bin": br["bin"],
                    "scalar_range": [br["scalar_min"], br["scalar_max"]],
                    "success_sample_id": int(a["sample_id"]),
                    "failure_sample_id": int(b["sample_id"]),
                    "success_answer": str(a.get("final_answer")),
                    "failure_answer": str(b.get("final_answer")),
                    "failure_type": b.get("error_type"),
                }
            )

        binning_serializable = {}
        for k, v in bin_info.items():
            if k == "bins":
                continue
            if isinstance(v, np.ndarray):
                binning_serializable[k] = v.astype(float).tolist()
            else:
                binning_serializable[k] = v

        scalar_results[scalar_key] = {
            "binning": binning_serializable,
            "bins": bin_rows,
            "summary": summary,
            "top_examples": top_examples,
        }

    # Plot representative scatter.
    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    if representative_scatter is not None:
        plt.figure(figsize=(6, 5))
        x = np.asarray(representative_scatter["x"])
        yv = np.asarray(representative_scatter["y"])
        corr = np.asarray(representative_scatter["correct"])
        plt.scatter(x[corr == 1], yv[corr == 1], s=16, alpha=0.7, label="correct")
        plt.scatter(x[corr == 0], yv[corr == 0], s=16, alpha=0.7, label="wrong")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title(
            f"Within-bin PI Scatter ({representative_scalar}, bin={representative_scatter['bin']})\n"
            f"delta_acc={representative_scatter['delta_acc']:.3f}"
        )
        plt.legend()
        plt.tight_layout()
        plt.savefig(plots_dir / "figure1_same_scalar_pi_scatter.png", dpi=160)
        plt.close()

    # Histogram of all deltas for first scalar.
    if scalar_results:
        first_scalar = next(iter(scalar_results))
        deltas = [row["delta_acc"] for row in scalar_results[first_scalar]["bins"]]
        if deltas:
            plt.figure(figsize=(6, 4))
            plt.hist(deltas, bins=20)
            plt.xlabel("Delta Acc (max_cluster_acc - min_cluster_acc)")
            plt.ylabel("Count")
            plt.title(f"Delta Acc Distribution ({first_scalar})")
            plt.tight_layout()
            plt.savefig(plots_dir / "figure2_delta_acc_hist.png", dpi=160)
            plt.close()

    out = {
        "pi_source": analysis_cfg.get("pi_source", "pca"),
        "scalar_results": scalar_results,
    }
    save_json(run_dir / "within_bin.json", out)
    return out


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
    raw_payload = load_pickle(Path(args.raw_path) if args.raw_path else run_dir / "raw.pkl")
    basis = load_pickle(Path(args.basis_path) if args.basis_path else run_dir / "basis.pkl")
    run_within_bin(raw_payload, basis, cfg, run_dir)


if __name__ == "__main__":
    main()
