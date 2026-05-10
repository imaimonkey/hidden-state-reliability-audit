from __future__ import annotations

import argparse
import copy
import os
import shutil
import time
from pathlib import Path
from typing import Any


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            break
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _configure_runtime_hf_env() -> None:
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    if any(str(os.environ.get(key) or "").strip() for key in ("HF_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE")):
        return

    repo_root = Path(__file__).resolve().parents[2]
    min_free_gb = float(os.environ.get("HF_CACHE_MIN_FREE_GB", "25"))
    min_free_bytes = int(min_free_gb * (1024**3))
    home_cache = Path(os.environ.get("HOME", str(Path.home()))).expanduser() / ".cache" / "huggingface"
    candidates: list[Path] = [home_cache]

    slurm_tmpdir = str(os.environ.get("SLURM_TMPDIR") or "").strip()
    if slurm_tmpdir:
        candidates.append(Path(slurm_tmpdir).expanduser() / "huggingface")

    user_name = str(os.environ.get("USER") or "").strip()
    if user_name:
        candidates.append(Path("/scratch") / user_name / "huggingface")

    candidates.append(repo_root / ".cache" / "huggingface")

    best_path = candidates[0]
    best_free = -1
    for candidate in candidates:
        free_bytes = _free_bytes(candidate)
        if free_bytes > best_free:
            best_path = candidate
            best_free = free_bytes
        if free_bytes >= min_free_bytes:
            best_path = candidate
            break

    os.environ["HF_CACHE_DIR"] = str(best_path)
    os.environ["HF_HOME"] = str(best_path)
    os.environ["HF_HUB_CACHE"] = str(best_path / "hub")
    Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)


_configure_runtime_hf_env()

import numpy as np

from provenance_gsm8k.src.analysis.compute_value import run_compute_value_analysis
from provenance_gsm8k.src.analysis.mechanistic import build_mechanistic_summary
from provenance_gsm8k.src.analysis.predictive_models import run_predictive_models
from provenance_gsm8k.src.analysis.run_trace import build_run_trace
from provenance_gsm8k.src.analysis.router_models import fit_router_families
from provenance_gsm8k.src.analysis.within_bin import run_within_bin
from provenance_gsm8k.src.collect.collect_hidden import collect_hidden
from provenance_gsm8k.src.collect.reuse import (
    collect_cache_enabled,
    collect_cache_link_mode,
    find_collect_cache_candidate,
    local_collect_cache_hit,
    materialize_collect_cache,
    write_collect_cache_record,
)
from provenance_gsm8k.src.decode.provenance_steering import run_decode_ablation
from provenance_gsm8k.src.decompose.pca_basis import run_pca
from provenance_gsm8k.src.decompose.supervised_basis import run_supervised
from provenance_gsm8k.src.utils.io import (
    init_run_dir,
    load_pickle,
    load_yaml,
    save_json,
    save_pickle,
)


def _scalar_distribution(raw_payload: dict[str, Any]) -> dict[str, Any]:
    out = {}
    records = raw_payload.get("records", [])
    if not records:
        return out
    keys = sorted(records[0].get("scalars", {}).keys())
    for k in keys:
        vals = [r.get("scalars", {}).get(k) for r in records]
        arr = np.asarray([np.nan if v is None else float(v) for v in vals], dtype=np.float32)
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            continue
        out[k] = {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "q10": float(np.quantile(arr, 0.10)),
            "q50": float(np.quantile(arr, 0.50)),
            "q90": float(np.quantile(arr, 0.90)),
        }
    return out


def build_report(
    run_dir: Path,
    raw_payload: dict[str, Any],
    within_bin: dict[str, Any] | None,
    predictive: dict[str, Any] | None,
    decode: dict[str, Any] | None,
    mechanistic: dict[str, Any] | None = None,
    compute_value: dict[str, Any] | None = None,
) -> dict[str, Any]:
    collect_summary_path = run_dir / "collect_summary.json"
    collect_summary = {}
    if collect_summary_path.exists():
        import json

        collect_summary = json.loads(collect_summary_path.read_text(encoding="utf-8"))

    table1 = {
        "baseline_accuracy": {
            "greedy_or_base": float(collect_summary.get("accuracy", 0.0)),
            "temp_sampling_single": float(decode["accuracy"].get("sample_single", 0.0)) if decode else None,
        },
        "scalar_distribution": _scalar_distribution(raw_payload),
    }

    table2 = {
        "within_bin_results": within_bin.get("scalar_results", {}) if within_bin else {},
        "delta_acc_summary": {
            k: v.get("summary", {})
            for k, v in (within_bin.get("scalar_results", {}) if within_bin else {}).items()
        },
        "top_examples": {
            k: v.get("top_examples", [])
            for k, v in (within_bin.get("scalar_results", {}) if within_bin else {}).items()
        },
    }

    table3 = predictive if predictive else {}

    table4 = decode if decode else {}
    table5 = mechanistic if mechanistic else {}
    table6 = compute_value if compute_value else {}

    report = {
        "table_1_baseline_and_scalar_distribution": table1,
        "table_2_within_bin_clustering": table2,
        "table_3_predictive_model_comparison": table3,
        "table_4_provenance_decoding_ablation": table4,
        "table_5_mechanistic_disagreement": table5,
        "table_6_value_of_compute": table6,
        "figures": {
            "figure1_same_scalar_pi_scatter": str(run_dir / "plots" / "figure1_same_scalar_pi_scatter.png"),
            "figure2_delta_acc_hist": str(run_dir / "plots" / "figure2_delta_acc_hist.png"),
            "figure3_calibration_curve": str(run_dir / "plots" / "figure3_calibration_curve.png"),
            "figure4_selective_frontier": str(run_dir / "selective_frontier.csv"),
            "figure5_risk_coverage": str(run_dir / "risk_coverage.json"),
        },
    }
    return report


def _prepare_collect_reuse(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any] | None:
    if not collect_cache_enabled(cfg):
        return None

    local_record = local_collect_cache_hit(cfg, run_dir)
    if local_record is not None:
        source = Path(str(local_record.get("source_run_dir") or run_dir))
        print(f"[collect-cache] local reuse: {source}")
        return {
            "status": "local",
            "source_run_dir": source,
            "reuse_mode": str(local_record.get("reuse_mode") or "local"),
        }

    source_run_dir = find_collect_cache_candidate(cfg, run_dir)
    if source_run_dir is None:
        return None

    requested_mode = collect_cache_link_mode(cfg)
    realized_mode = materialize_collect_cache(source_run_dir, run_dir, mode=requested_mode)
    write_collect_cache_record(
        cfg,
        run_dir=run_dir,
        source_run_dir=source_run_dir,
        reuse_mode=f"reused_{realized_mode}",
    )
    print(f"[collect-cache] reused from {source_run_dir} via {realized_mode}")
    return {
        "status": "external",
        "source_run_dir": source_run_dir,
        "reuse_mode": realized_mode,
    }


def run_pipeline(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    cfg_snapshot = copy.deepcopy(cfg)
    collect_reuse = None
    if bool(cfg["execution"].get("run_collect", True)) and bool(cfg["collect"].get("enabled", True)):
        collect_reuse = _prepare_collect_reuse(cfg_snapshot, run_dir)
    save_json(run_dir / "config.snapshot.json", cfg_snapshot)
    phase_timings: dict[str, float] = {}
    pipeline_started = time.perf_counter()

    raw_payload = None
    if bool(cfg["execution"].get("run_collect", True)) and bool(cfg["collect"].get("enabled", True)):
        started = time.perf_counter()
        if collect_reuse is not None:
            raw_payload = load_pickle(run_dir / "raw.pkl")
        else:
            raw_payload = collect_hidden(cfg, run_dir)
            write_collect_cache_record(
                cfg_snapshot,
                run_dir=run_dir,
                source_run_dir=run_dir,
                reuse_mode="fresh",
            )
        phase_timings["collect_seconds"] = float(time.perf_counter() - started)
    else:
        started = time.perf_counter()
        raw_payload = load_pickle(run_dir / "raw.pkl")
        phase_timings["collect_seconds"] = float(time.perf_counter() - started)

    basis = None
    if bool(cfg["execution"].get("run_decompose", True)) and bool(cfg["decompose"].get("enabled", True)):
        started = time.perf_counter()
        basis = run_pca(raw_payload, cfg, run_dir)
        basis = run_supervised(raw_payload, basis, cfg, run_dir)
        phase_timings["decompose_seconds"] = float(time.perf_counter() - started)
    else:
        started = time.perf_counter()
        basis = load_pickle(run_dir / "basis.pkl")
        phase_timings["decompose_seconds"] = float(time.perf_counter() - started)

    within_bin = None
    predictive = None
    if bool(cfg["execution"].get("run_analysis", True)):
        started = time.perf_counter()
        if bool(cfg["analysis"].get("enabled", True)):
            within_bin = run_within_bin(raw_payload, basis, cfg, run_dir)
        if bool(cfg["predictive"].get("enabled", True)):
            predictive = run_predictive_models(basis, cfg, run_dir)
        phase_timings["analysis_seconds"] = float(time.perf_counter() - started)

    decode = None
    mechanistic = None
    compute_value = None
    if bool(cfg["execution"].get("run_decode", True)) and bool(cfg["decode"].get("enabled", True)):
        started = time.perf_counter()
        router_payload = fit_router_families(basis, raw_payload, cfg, run_dir)
        decode = run_decode_ablation(basis, cfg, run_dir, raw_payload=raw_payload, router_payload=router_payload)
        import json

        trace_rows = [
            json.loads(line)
            for line in (run_dir / "decode_trace.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        mechanistic = build_mechanistic_summary(
            raw_payload=raw_payload,
            basis=basis,
            router_payload=router_payload,
            decode=decode,
            run_dir=run_dir,
            trace_rows=trace_rows,
        )
        if bool((cfg.get("compute_value", {}) or {}).get("enabled", False)):
            compute_value = run_compute_value_analysis(
                basis=basis,
                raw_payload=raw_payload,
                router_payload=router_payload,
                cfg=cfg,
                run_dir=run_dir,
                trace_rows=trace_rows,
            )
        phase_timings["decode_seconds"] = float(time.perf_counter() - started)

    report = build_report(run_dir, raw_payload, within_bin, predictive, decode, mechanistic, compute_value)
    phase_timings["total_seconds"] = float(time.perf_counter() - pipeline_started)
    save_json(run_dir / "pipeline_timing.json", phase_timings)

    trace_summary = build_run_trace(
        cfg=cfg,
        raw_payload=raw_payload,
        basis=basis,
        within_bin=within_bin,
        predictive=predictive,
        decode=decode,
        run_dir=run_dir,
        phase_timings=phase_timings,
    )
    save_json(run_dir / "run_trace_summary.json", trace_summary)
    report["trace_artifacts"] = {
        "run_trace_summary": str(run_dir / "run_trace_summary.json"),
        "decode_trace": str(run_dir / "decode_trace.jsonl"),
        "pipeline_timing": str(run_dir / "pipeline_timing.json"),
    }
    save_json(run_dir / "analysis.json", report)

    # Keep a compact final artifact summary.
    save_pickle(
        run_dir / "artifacts.pkl",
        {
            "raw_meta": raw_payload.get("meta", {}),
            "basis_meta": basis.get("meta", {}),
            "report": report,
            "trace_summary": trace_summary,
            "phase_timings": phase_timings,
            "compute_value": compute_value,
        },
    )

    return report


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_dir = Path(args.run_dir) if args.run_dir else init_run_dir(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)

    report = run_pipeline(cfg, run_dir)
    print(f"[pipeline] done: {run_dir}")
    print(f"[pipeline] analysis: {run_dir / 'analysis.json'}")
    print(f"[pipeline] table4 decode keys: {list(report.get('table_4_provenance_decoding_ablation', {}).keys())}")


if __name__ == "__main__":
    main()
