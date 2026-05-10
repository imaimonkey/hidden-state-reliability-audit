#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_intervention_maintrack.yaml"),
    )
    ap.add_argument(
        "--runs-root",
        default=str(ROOT / "provenance_gsm8k" / "outputs" / "runs"),
    )
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    from provenance_gsm8k.src.analysis.intervention import run_intervention_suite
    from provenance_gsm8k.src.analysis.proof_report import _extract_run_row, _scope_rows
    from provenance_gsm8k.src.utils.io import load_yaml, save_json

    args = parse_args()
    protocol = load_yaml(args.protocol)
    core_protocol = load_yaml(protocol["core_protocol"])
    output_dir = (ROOT / protocol["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    selection = protocol.get("selection", {}) or {}
    selected_models = {str(item) for item in selection.get("models", [])}
    selected_datasets = {str(item) for item in selection.get("datasets", [])}
    selected_seeds = {int(item) for item in selection.get("seeds", [])}

    required_artifacts = list(core_protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", []))
    required_artifacts.extend(["raw.pkl", "basis.pkl", "config.snapshot.json"])

    runs_root = Path(args.runs_root)
    rows = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        if not (run_dir / "config.snapshot.json").exists():
            continue
        rows.append(_extract_run_row(run_dir, required_artifacts))

    scoped = _scope_rows(rows, core_protocol)
    scoped = [
        row
        for row in scoped
        if row.get("regime") == "zeroshot"
        and row.get("artifacts_complete")
        and (not selected_seeds or int(row.get("seed")) in selected_seeds)
        and (not selected_models or str(row.get("model_path")) in selected_models)
        and (not selected_datasets or str(row.get("dataset_name")) in selected_datasets)
    ]

    if args.dry_run:
        for row in scoped:
            print(f"RUN_DIR={row['run_dir']} intervention {Path(args.protocol).resolve()}")
        print(f"[intervention] planned_runs={len(scoped)}")
        return

    matrix_rows = []
    run_summaries = []
    for row in scoped:
        run_dir = Path(str(row["run_dir"]))
        summary = run_intervention_suite(run_dir, protocol, skip_existing=args.skip_existing)
        run_summaries.append(summary)
        monotonic = summary.get("monotonic_checks", {}) or {}
        matrix_rows.append(
            {
                "run_name": run_dir.name,
                "dataset_name": summary.get("dataset_name"),
                "model_path": summary.get("model_path"),
                "seed": summary.get("seed"),
                "selected_samples": summary.get("selected_samples"),
                "provenance_positive_accuracy": ((summary.get("directions", {}) or {}).get("provenance_positive", {}) or {}).get("accuracy"),
                "provenance_negative_accuracy": ((summary.get("directions", {}) or {}).get("provenance_negative", {}) or {}).get("accuracy"),
                "provenance_positive_trigger_rate": ((summary.get("directions", {}) or {}).get("provenance_positive", {}) or {}).get("trigger_rate"),
                "provenance_negative_trigger_rate": ((summary.get("directions", {}) or {}).get("provenance_negative", {}) or {}).get("trigger_rate"),
                "monotonic_trigger_rate_shift": monotonic.get("trigger_rate_shift"),
                "monotonic_failure_score_shift": monotonic.get("failure_score_shift"),
                "monotonic_accuracy_shift": monotonic.get("accuracy_shift"),
            }
        )

    save_json(output_dir / "intervention_eval.json", {"rows": run_summaries, "n_runs": int(len(run_summaries))})
    _write_csv(output_dir / "intervention_matrix.csv", matrix_rows)
    print(f"[intervention] runs={len(run_summaries)}")
    print(f"[intervention] eval={output_dir / 'intervention_eval.json'}")
    print(f"[intervention] matrix={output_dir / 'intervention_matrix.csv'}")


if __name__ == "__main__":
    main()
