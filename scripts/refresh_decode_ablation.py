#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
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


def _decode_artifacts_current(run_dir: Path) -> bool:
    payload = _load_json(run_dir / "decode_ablation.json") or {}
    accuracy = payload.get("accuracy", {})
    efficiency = payload.get("efficiency", {})
    if not any(str(key).startswith("trigger_sc_scalar_") for key in accuracy.keys()):
        return False
    if efficiency.get("trigger_sc_gain_over_best_scalar_matched_budget") is None:
        return False
    if efficiency.get("frontier_gain_over_best_scalar") is None:
        return False
    budget_sweep = _load_json(run_dir / "budget_sweep.json") or {}
    if budget_sweep.get("frontier_summary") is None:
        return False
    required = [
        run_dir / "decode_trace.jsonl",
        run_dir / "router_models_summary.json",
        run_dir / "risk_coverage.json",
        run_dir / "selective_frontier.csv",
    ]
    return all(path.exists() for path in required)


def parse_args() -> argparse.Namespace:
    root = repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--runs-root",
        default=str(root / "provenance_gsm8k" / "outputs" / "runs"),
    )
    ap.add_argument(
        "--run-dirs",
        default="",
        help="Comma-separated run directory names under runs-root. Empty means scan all runs.",
    )
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def main() -> None:
    from provenance_gsm8k.src.decode.provenance_steering import run_decode_ablation
    from provenance_gsm8k.src.utils.io import load_pickle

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
        if not (run_dir / "basis.pkl").exists():
            continue
        if not args.force and _decode_artifacts_current(run_dir):
            print(f"[refresh-decode] skip {run_dir.name}: decode artifacts already current")
            continue

        cfg = json.loads((run_dir / "config.snapshot.json").read_text(encoding="utf-8"))
        basis = load_pickle(run_dir / "basis.pkl")
        print(f"[refresh-decode] rerun {run_dir}")
        run_decode_ablation(basis, cfg, run_dir)


if __name__ == "__main__":
    main()
