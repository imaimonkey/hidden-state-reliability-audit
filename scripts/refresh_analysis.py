#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _has_complete_analysis_artifacts(run_dir: Path, *, skip_decode: bool) -> bool:
    required = [
        run_dir / "analysis.json",
        run_dir / "run_trace_summary.json",
        run_dir / "predictive_sweep.json",
        run_dir / "predictive_bootstrap.json",
    ]
    if not skip_decode:
        required.extend(
            [
                run_dir / "decode_ablation.json",
                run_dir / "decode_trace.jsonl",
                run_dir / "router_models_summary.json",
                run_dir / "mechanistic_summary.json",
                run_dir / "error_taxonomy.json",
                run_dir / "budget_sweep.json",
                run_dir / "risk_coverage.json",
                run_dir / "selective_frontier.csv",
            ]
        )
    return all(path.exists() for path in required)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-root",
        default=str(ROOT / "provenance_gsm8k" / "outputs" / "runs"),
    )
    ap.add_argument(
        "--run-dirs",
        default="",
        help="Comma-separated run directory names under runs-root. Empty means scan all runs.",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-decode", action="store_true")
    return ap.parse_args()


def main() -> None:
    from provenance_gsm8k.src.analysis.mechanistic import build_mechanistic_summary
    from provenance_gsm8k.src.analysis.predictive_models import run_predictive_models
    from provenance_gsm8k.src.analysis.router_models import fit_router_families
    from provenance_gsm8k.src.analysis.run_trace import build_run_trace
    from provenance_gsm8k.src.analysis.within_bin import run_within_bin
    from provenance_gsm8k.src.decode.provenance_steering import run_decode_ablation
    from provenance_gsm8k.src.run_pipeline import build_report
    from provenance_gsm8k.src.utils.io import load_pickle, save_json

    args = parse_args()
    runs_root = Path(args.runs_root)
    selected = {name.strip() for name in args.run_dirs.split(",") if name.strip()}

    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        if selected and run_dir.name not in selected:
            continue
        if not (run_dir / "config.snapshot.json").exists():
            continue
        if not (run_dir / "raw.pkl").exists():
            continue
        if not (run_dir / "basis.pkl").exists():
            continue
        has_new_artifacts = _has_complete_analysis_artifacts(run_dir, skip_decode=args.skip_decode)
        if not args.force and has_new_artifacts:
            print(f"[refresh-analysis] skip {run_dir.name}: analysis already present")
            continue

        cfg = json.loads((run_dir / "config.snapshot.json").read_text(encoding="utf-8"))
        raw_payload = load_pickle(run_dir / "raw.pkl")
        basis = load_pickle(run_dir / "basis.pkl")

        phase_timings = _load_json(run_dir / "pipeline_timing.json") or {}
        started = time.perf_counter()
        within_bin = run_within_bin(raw_payload, basis, cfg, run_dir) if bool(cfg.get("analysis", {}).get("enabled", True)) else None
        predictive = run_predictive_models(basis, cfg, run_dir) if bool(cfg.get("predictive", {}).get("enabled", True)) else None
        phase_timings["analysis_seconds"] = float(time.perf_counter() - started)

        decode = _load_json(run_dir / "decode_ablation.json")
        mechanistic = _load_json(run_dir / "mechanistic_summary.json")
        if not args.skip_decode and bool(cfg.get("decode", {}).get("enabled", True)):
            started = time.perf_counter()
            router_payload = fit_router_families(basis, raw_payload, cfg, run_dir)
            decode = run_decode_ablation(basis, cfg, run_dir, raw_payload=raw_payload, router_payload=router_payload)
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
            phase_timings["decode_seconds"] = float(time.perf_counter() - started)

        report = build_report(run_dir, raw_payload, within_bin, predictive, decode, mechanistic)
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
        save_json(run_dir / "pipeline_timing.json", phase_timings)
        report["trace_artifacts"] = {
            "run_trace_summary": str(run_dir / "run_trace_summary.json"),
            "decode_trace": str(run_dir / "decode_trace.jsonl"),
            "pipeline_timing": str(run_dir / "pipeline_timing.json"),
        }
        save_json(run_dir / "analysis.json", report)
        save_json(run_dir / "run_trace_summary.json", trace_summary)
        print(f"[refresh-analysis] refreshed {run_dir.name}")


if __name__ == "__main__":
    main()
