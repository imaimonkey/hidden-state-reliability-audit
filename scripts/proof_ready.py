#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()


def python_bin() -> str:
    venv = ROOT / ".venv" / "bin" / "python"
    if venv.exists():
        return str(venv)
    return sys.executable


def run(cmd: list[str]) -> int:
    proc = subprocess.run(cmd, cwd=ROOT)
    return proc.returncode


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor")
    doctor.add_argument("--output-dir", default="results/proof_setup")
    doctor.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol.yaml")
    doctor.add_argument("--model-paths", default="")
    doctor.add_argument("--refresh-required", action="store_true")

    plan = sub.add_parser("plan")
    plan.add_argument("--skip-existing", action="store_true")
    plan.add_argument("--regimes", default="")
    plan.add_argument("--seeds", default="")
    plan.add_argument("--datasets", default="")
    plan.add_argument("--model-paths", default="")
    plan.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol.yaml")

    run = sub.add_parser("run")
    run.add_argument("--skip-existing", action="store_true")
    run.add_argument("--regimes", default="")
    run.add_argument("--seeds", default="")
    run.add_argument("--datasets", default="")
    run.add_argument("--model-paths", default="")
    run.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol.yaml")

    submit = sub.add_parser("submit")
    submit.add_argument("--skip-existing", action="store_true")
    submit.add_argument("--regimes", default="")
    submit.add_argument("--seeds", default="")
    submit.add_argument("--datasets", default="")
    submit.add_argument("--model-paths", default="")
    submit.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol.yaml")

    refresh = sub.add_parser("refresh-decode")
    refresh.add_argument("--run-dirs", default="")
    refresh.add_argument("--force", action="store_true")
    refresh.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")

    refresh_analysis = sub.add_parser("refresh-analysis")
    refresh_analysis.add_argument("--run-dirs", default="")
    refresh_analysis.add_argument("--force", action="store_true")
    refresh_analysis.add_argument("--skip-decode", action="store_true")
    refresh_analysis.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")

    report = sub.add_parser("report")
    report.add_argument("--output-dir", default="results/proof_current")
    report.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    report.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol.yaml")

    value_of_compute = sub.add_parser("value-of-compute-report")
    value_of_compute.add_argument("--output-dir", default="results/proof_value_of_compute_core")
    value_of_compute.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    value_of_compute.add_argument(
        "--protocol",
        default="provenance_gsm8k/configs/proof_protocol_value_of_compute_core.yaml",
    )

    audit = sub.add_parser("audit-report")
    audit.add_argument("--output-dir", default="results/reliability_audit/report")
    audit.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    audit.add_argument(
        "--core-protocol",
        default="provenance_gsm8k/configs/proof_protocol_reliability_audit_core.yaml",
    )
    audit.add_argument(
        "--transfer-protocol",
        default="provenance_gsm8k/configs/proof_protocol_reliability_audit_transfer.yaml",
    )

    paper_final = sub.add_parser("paper-final-report")
    paper_final.add_argument("--output-dir", default="results/proof_zs_paper_final")
    paper_final.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    paper_final.add_argument(
        "--protocol",
        default="provenance_gsm8k/configs/proof_protocol_zeroshot_paper_final.yaml",
    )

    final_state = sub.add_parser("final-state-report")
    final_state.add_argument("--output-dir", default="results/final_state")
    final_state.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    final_state.add_argument(
        "--core-protocol",
        default="provenance_gsm8k/configs/proof_protocol_zeroshot_gsm8k_core.yaml",
    )
    final_state.add_argument(
        "--mixed-protocol",
        default="provenance_gsm8k/configs/proof_protocol_final_state.yaml",
    )
    final_state.add_argument(
        "--rescue-report",
        default="results/submission_rescue/submission_rescue_report.json",
    )

    maintrack = sub.add_parser("maintrack-state")
    maintrack.add_argument("--output-dir", default="results/maintrack_state")
    maintrack.add_argument(
        "--final-state-summary",
        default="results/final_state/final_state_summary.json",
    )
    maintrack.add_argument(
        "--transfer-protocol",
        default="provenance_gsm8k/configs/proof_protocol_transfer_maintrack.yaml",
    )
    maintrack.add_argument(
        "--longpaper-core-protocol",
        default="provenance_gsm8k/configs/proof_protocol_zeroshot_longpaper.yaml",
    )
    maintrack.add_argument(
        "--final-experiment-spec",
        default="MAINTRACK_FINAL_EXPERIMENT.yaml",
    )
    maintrack.add_argument(
        "--final-experiment-doc",
        default="MAINTRACK_FINAL_EXPERIMENT.md",
    )

    transfer = sub.add_parser("transfer")
    transfer.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    transfer.add_argument("--protocol", default="provenance_gsm8k/configs/proof_protocol_transfer.yaml")

    intervention = sub.add_parser("intervention")
    intervention.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    intervention.add_argument(
        "--protocol",
        default="provenance_gsm8k/configs/proof_protocol_intervention_maintrack.yaml",
    )
    intervention.add_argument("--skip-existing", action="store_true")
    intervention.add_argument("--dry-run", action="store_true")

    paper_final_transfer = sub.add_parser("paper-final-transfer")
    paper_final_transfer.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    paper_final_transfer.add_argument(
        "--protocol",
        default="provenance_gsm8k/configs/proof_protocol_transfer_paper_final.yaml",
    )

    longpaper = sub.add_parser("longpaper-report")
    longpaper.add_argument("--runs-root", default="provenance_gsm8k/outputs/runs")
    longpaper.add_argument("--core-protocol", default="provenance_gsm8k/configs/proof_protocol_zeroshot_longpaper.yaml")
    longpaper.add_argument("--transfer-protocol", default="provenance_gsm8k/configs/proof_protocol_transfer.yaml")
    longpaper.add_argument("--output-dir", default="results/longpaper_v1")

    return ap.parse_args()


def main() -> None:
    args = parse_args()
    pybin = python_bin()

    if args.command == "doctor":
        cmd = [
            pybin,
            "scripts/validate_proof_setup.py",
            "--output-dir",
            args.output_dir,
            "--protocol",
            args.protocol,
            "--model-paths",
            args.model_paths,
        ]
        if args.refresh_required:
            cmd.append("--refresh-required")
        code = run(cmd)
        raise SystemExit(code)

    if args.command in {"plan", "run", "submit"}:
        executor = {
            "plan": "print",
            "run": "local",
            "submit": "sbatch",
        }[args.command]
        cmd = [pybin, "scripts/run_proof_matrix.py", "--executor", executor, "--protocol", args.protocol]
        if args.skip_existing:
            cmd.append("--skip-existing")
        if args.regimes:
            cmd.extend(["--regimes", args.regimes])
        if args.seeds:
            cmd.extend(["--seeds", args.seeds])
        if args.datasets:
            cmd.extend(["--datasets", args.datasets])
        if args.model_paths:
            cmd.extend(["--model-paths", args.model_paths])
        raise SystemExit(run(cmd))

    if args.command == "refresh-decode":
        cmd = [
            pybin,
            "scripts/refresh_decode_ablation.py",
            "--runs-root",
            args.runs_root,
        ]
        if args.run_dirs:
            cmd.extend(["--run-dirs", args.run_dirs])
        if args.force:
            cmd.append("--force")
        raise SystemExit(run(cmd))

    if args.command == "refresh-analysis":
        cmd = [
            pybin,
            "scripts/refresh_analysis.py",
            "--runs-root",
            args.runs_root,
        ]
        if args.run_dirs:
            cmd.extend(["--run-dirs", args.run_dirs])
        if args.force:
            cmd.append("--force")
        if args.skip_decode:
            cmd.append("--skip-decode")
        raise SystemExit(run(cmd))

    if args.command == "report":
        cmd = [
            pybin,
            "-m",
            "provenance_gsm8k.src.analysis.proof_report",
            "--runs-root",
            args.runs_root,
            "--output-dir",
            args.output_dir,
            "--protocol",
            args.protocol,
        ]
        raise SystemExit(run(cmd))

    if args.command == "value-of-compute-report":
        cmd = [
            pybin,
            "scripts/value_of_compute_report.py",
            "--runs-root",
            args.runs_root,
            "--output-dir",
            args.output_dir,
            "--protocol",
            args.protocol,
        ]
        raise SystemExit(run(cmd))

    if args.command == "audit-report":
        cmd = [
            pybin,
            "scripts/reliability_audit_report.py",
            "--runs-root",
            args.runs_root,
            "--output-dir",
            args.output_dir,
            "--core-protocol",
            args.core_protocol,
            "--transfer-protocol",
            args.transfer_protocol,
        ]
        raise SystemExit(run(cmd))

    if args.command == "paper-final-report":
        cmd = [
            pybin,
            "-m",
            "provenance_gsm8k.src.analysis.paper_final_report",
            "--runs-root",
            args.runs_root,
            "--output-dir",
            args.output_dir,
            "--protocol",
            args.protocol,
        ]
        raise SystemExit(run(cmd))

    if args.command == "final-state-report":
        cmd = [
            pybin,
            "scripts/final_state_report.py",
            "--runs-root",
            args.runs_root,
            "--output-dir",
            args.output_dir,
            "--core-protocol",
            args.core_protocol,
            "--mixed-protocol",
            args.mixed_protocol,
            "--rescue-report",
            args.rescue_report,
        ]
        raise SystemExit(run(cmd))

    if args.command == "maintrack-state":
        cmd = [
            pybin,
            "scripts/maintrack_state_report.py",
            "--output-dir",
            args.output_dir,
            "--final-state-summary",
            args.final_state_summary,
            "--transfer-protocol",
            args.transfer_protocol,
            "--longpaper-core-protocol",
            args.longpaper_core_protocol,
            "--final-experiment-spec",
            args.final_experiment_spec,
            "--final-experiment-doc",
            args.final_experiment_doc,
        ]
        raise SystemExit(run(cmd))

    if args.command == "transfer":
        cmd = [
            pybin,
            "scripts/run_transfer_matrix.py",
            "--runs-root",
            args.runs_root,
            "--protocol",
            args.protocol,
        ]
        raise SystemExit(run(cmd))

    if args.command == "intervention":
        cmd = [
            pybin,
            "scripts/run_intervention_matrix.py",
            "--runs-root",
            args.runs_root,
            "--protocol",
            args.protocol,
        ]
        if args.skip_existing:
            cmd.append("--skip-existing")
        if args.dry_run:
            cmd.append("--dry-run")
        raise SystemExit(run(cmd))

    if args.command == "paper-final-transfer":
        cmd = [
            pybin,
            "scripts/run_transfer_matrix.py",
            "--runs-root",
            args.runs_root,
            "--protocol",
            args.protocol,
        ]
        raise SystemExit(run(cmd))

    if args.command == "longpaper-report":
        cmd = [
            pybin,
            "scripts/longpaper_report.py",
            "--runs-root",
            args.runs_root,
            "--core-protocol",
            args.core_protocol,
            "--transfer-protocol",
            args.transfer_protocol,
            "--output-dir",
            args.output_dir,
        ]
        raise SystemExit(run(cmd))


if __name__ == "__main__":
    main()
