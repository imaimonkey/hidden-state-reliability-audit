#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "maintrack_state"),
    )
    ap.add_argument(
        "--final-state-summary",
        default=str(ROOT / "results" / "final_state" / "final_state_summary.json"),
    )
    ap.add_argument(
        "--transfer-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_transfer_maintrack.yaml"),
    )
    ap.add_argument(
        "--longpaper-core-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_zeroshot_longpaper.yaml"),
    )
    ap.add_argument(
        "--final-experiment-spec",
        default=str(ROOT / "MAINTRACK_FINAL_EXPERIMENT.yaml"),
    )
    ap.add_argument(
        "--final-experiment-doc",
        default=str(ROOT / "MAINTRACK_FINAL_EXPERIMENT.md"),
    )
    return ap.parse_args()


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _metrics_are_numeric_only(root: Path) -> bool:
    metrics_text = (root / "provenance_gsm8k" / "src" / "utils" / "metrics.py").read_text(encoding="utf-8")
    collect_text = (root / "provenance_gsm8k" / "src" / "collect" / "collect_hidden.py").read_text(encoding="utf-8")
    has_numeric_parser = "NUMBER_RE = re.compile" in metrics_text and "def numeric_equal" in metrics_text
    digit_token_answer_prob = "first_digit_token(sample.gold_answer)" in collect_text
    return has_numeric_parser and digit_token_answer_prob


def _has_math500_protocol(root: Path) -> bool:
    config_dir = root / "provenance_gsm8k" / "configs"
    for path in config_dir.glob("*.yaml"):
        text = path.read_text(encoding="utf-8").lower()
        if "math500" in text or "math-500" in text:
            return True
    return False


def _has_intervention_entrypoint(root: Path) -> bool:
    required_paths = [
        root / "scripts" / "run_intervention_matrix.py",
        root / "provenance_gsm8k" / "configs" / "proof_protocol_intervention_maintrack.yaml",
    ]
    optional_impl_paths = [
        root / "scripts" / "run_intervention_matrix.py",
        root / "provenance_gsm8k" / "src" / "analysis" / "intervention.py",
    ]
    return all(path.exists() for path in required_paths) and any(path.exists() for path in optional_impl_paths)


def _protocol_uses_svamp(path: Path) -> bool:
    text = path.read_text(encoding="utf-8").lower()
    return "svamp" in text


def _protocol_uses_math500(path: Path) -> bool:
    text = path.read_text(encoding="utf-8").lower()
    return "math500" in text or "math-500" in text


def _locked_claim(final_state: dict[str, Any] | None) -> str:
    overall_state = str((final_state or {}).get("overall_state", "")).strip()
    if overall_state == "core_ready_with_svamp_boundary":
        return "GSM8K core claim is locked; SVAMP stays boundary/ablation only."
    if overall_state:
        return f"Current locked state: {overall_state}"
    return "Final-state summary missing; claim lock could not be confirmed."


def _build_summary(payload: dict[str, Any]) -> str:
    lines = [
        "# Main-Track Pre-Batch State",
        "",
        f"- final_state: `{payload['final_state']}`",
        f"- locked_claim: `{payload['locked_claim']}`",
        f"- final_experiment: `{payload['final_experiment_name']}`",
        f"- ready_for_maintrack_gpu_batch: `{payload['ready_for_maintrack_gpu_batch']}`",
        "",
        "## Final Version",
        "",
        f"- spec: `{payload['final_experiment_spec']}`",
        f"- doc: `{payload['final_experiment_doc']}`",
        f"- framing: `{payload['final_experiment_framing']}`",
        "",
        "## Safe Command",
        "",
        f"- `{payload['safe_command']}`",
        "",
        "## Do Not Run",
        "",
    ]
    for cmd in payload.get("do_not_run", []):
        lines.append(f"- `{cmd}`")

    lines.extend(["", "## Blockers", ""])
    blockers = list(payload.get("blockers", []))
    if blockers:
        for blocker in blockers:
            lines.append(f"- {blocker}")
    else:
        lines.append("- none")

    lines.extend(["", "## Priorities", ""])
    for item in payload.get("priorities", []):
        lines.append(f"- {item}")

    lines.extend(["", "## Next Commands", ""])
    for cmd in payload.get("next_commands", []):
        lines.append(f"- `{cmd}`")
    return "\n".join(lines) + "\n"


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    final_state = _load_json(Path(args.final_state_summary))
    transfer_protocol_path = Path(args.transfer_protocol).resolve()
    longpaper_protocol_path = Path(args.longpaper_core_protocol).resolve()
    final_experiment_spec_path = Path(args.final_experiment_spec).resolve()
    final_experiment_doc_path = Path(args.final_experiment_doc).resolve()
    transfer_protocol = _load_yaml(transfer_protocol_path)
    longpaper_protocol = _load_yaml(longpaper_protocol_path)
    final_experiment_spec = _load_yaml(final_experiment_spec_path) if final_experiment_spec_path.exists() else {}

    numeric_only_metrics = _metrics_are_numeric_only(ROOT)
    has_math500_protocol = _has_math500_protocol(ROOT)
    has_intervention_entrypoint = _has_intervention_entrypoint(ROOT)
    transfer_is_svamp_only = _protocol_uses_svamp(transfer_protocol_path) and not _protocol_uses_math500(transfer_protocol_path)

    blockers = []
    if numeric_only_metrics:
        blockers.append(
            "Evaluator is still numeric-only and collect uses first-digit answer-prob; MATH-500-style symbolic answers are not ready."
        )
    if not has_math500_protocol:
        blockers.append("No runnable MATH-500 proof protocol exists yet, so the next OOD benchmark batch cannot be launched safely.")
    if not has_intervention_entrypoint:
        blockers.append("No causal intervention runner/protocol exists yet, so the main novelty-strengthening experiment is not batch-ready.")
    if transfer_is_svamp_only:
        blockers.append("Current transfer suite is still GSM8K<->SVAMP only, so transfer results remain boundary evidence rather than main-track evidence.")

    if blockers:
        priorities = [
            "Keep the locked claim narrow: GSM8K core claim in the main text, SVAMP as boundary/sensitivity only.",
            "Finish the remaining code-level blockers before opening the next main-track GPU batch.",
        ]
        next_commands = [
            "python3 scripts/proof_ready.py final-state-report --output-dir results/final_state",
            "bash scripts/run_maintrack_final.sh",
        ]
    else:
        priorities = [
            "Core implementation blockers are cleared; the repo is ready for the canonical main-track batch.",
            "Run the GSM8K + MATH-500 core matrix first, then boundary SVAMP, then transfer/intervention summaries.",
            "Keep the paper framing narrow even after batch execution: scalar-controlled provenance geometry, causal evidence, and frozen transfer.",
        ]
        next_commands = [
            "MAINTRACK_ACTION=core bash scripts/run_maintrack_final.sh",
            "MAINTRACK_ACTION=boundary bash scripts/run_maintrack_final.sh",
            "MAINTRACK_ACTION=transfer bash scripts/run_maintrack_final.sh",
            "MAINTRACK_ACTION=intervention bash scripts/run_maintrack_final.sh",
        ]

    safe_command = "bash scripts/run_maintrack_final.sh"
    do_not_run = [
        "sbatch scripts/run_longpaper_ready.sh",
        "sbatch scripts/run_paper_final.sh",
    ]

    payload = {
        "final_state": str((final_state or {}).get("overall_state", "missing_final_state_summary")),
        "locked_claim": _locked_claim(final_state),
        "ready_for_maintrack_gpu_batch": not blockers,
        "safe_command": safe_command,
        "do_not_run": do_not_run,
        "blockers": blockers,
        "priorities": priorities,
        "next_commands": next_commands,
        "transfer_protocol": _display_path(transfer_protocol_path),
        "transfer_protocol_notes": list((transfer_protocol or {}).get("notes", []) or []),
        "longpaper_core_protocol": _display_path(longpaper_protocol_path),
        "final_experiment_name": str(final_experiment_spec.get("experiment_name", "missing_final_experiment_spec")),
        "final_experiment_framing": str(final_experiment_spec.get("paper_framing", "missing_final_experiment_spec")),
        "final_experiment_spec": _display_path(final_experiment_spec_path),
        "final_experiment_doc": _display_path(final_experiment_doc_path),
    }

    _save_json(output_dir / "maintrack_state_summary.json", payload)
    (output_dir / "maintrack_state_summary.md").write_text(_build_summary(payload), encoding="utf-8")
    print(f"[maintrack] ready_for_maintrack_gpu_batch={payload['ready_for_maintrack_gpu_batch']}")
    print(f"[maintrack] summary={output_dir / 'maintrack_state_summary.md'}")


if __name__ == "__main__":
    main()
