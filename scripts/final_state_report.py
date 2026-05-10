#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import mean
from typing import Any


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from provenance_gsm8k.src.analysis.paper_final_report import build_paper_final_bundle  # noqa: E402
from provenance_gsm8k.src.utils.io import save_json  # noqa: E402


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def safe_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def safe_mean(values: list[Any]) -> float | None:
    xs = [float(v) for v in values if safe_float(v) is not None]
    return float(mean(xs)) if xs else None


def fmt(value: Any, digits: int = 4) -> str:
    numeric = safe_float(value)
    if numeric is None:
        return "NA"
    return f"{numeric:.{digits}f}"


def choose_svamp_mode(rescue_payload: dict[str, Any]) -> dict[str, Any]:
    rows = [
        row
        for row in rescue_payload.get("slice_summary", [])
        if row.get("dataset") == "SVAMP"
        and row.get("mode") in {"submission_standard_pca", "submission_resid_linear", "submission_resid_qi"}
    ]
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_mode.setdefault(str(row.get("mode")), []).append(row)

    candidates = []
    for mode, items in sorted(by_mode.items()):
        candidate = {
            "mode": mode,
            "n_models": len(items),
            "models": ",".join(str(item.get("model")) for item in items),
            "mean_predictive_pass_fraction": safe_mean([item.get("predictive_pass_fraction") for item in items]),
            "mean_decode_frontier_pass_fraction": safe_mean(
                [item.get("decode_frontier_pass_fraction") for item in items]
            ),
            "mean_predictive_auc_gain": safe_mean([item.get("mean_predictive_auc_gain") for item in items]),
            "mean_predictive_accuracy_gain": safe_mean(
                [item.get("mean_predictive_accuracy_gain") for item in items]
            ),
            "mean_decode_frontier_gain_over_best_scalar": safe_mean(
                [item.get("mean_decode_frontier_gain_over_best_scalar") for item in items]
            ),
            "mean_router_auc_provenance": safe_mean([item.get("mean_router_auc_provenance") for item in items]),
            "mean_hidden_probe_minus_provenance": safe_mean(
                [item.get("mean_hidden_probe_minus_provenance") for item in items]
            ),
            "rows": items,
        }
        candidates.append(candidate)

    if not candidates:
        raise RuntimeError("No SVAMP rescue candidates were found.")

    def score(item: dict[str, Any]) -> tuple[float, float, float, float, float]:
        return (
            safe_float(item.get("mean_predictive_pass_fraction")) or float("-inf"),
            safe_float(item.get("mean_decode_frontier_pass_fraction")) or float("-inf"),
            safe_float(item.get("mean_predictive_auc_gain")) or float("-inf"),
            safe_float(item.get("mean_predictive_accuracy_gain")) or float("-inf"),
            safe_float(item.get("mean_router_auc_provenance")) or float("-inf"),
        )

    return max(candidates, key=score)


def build_final_state_payload(
    *,
    runs_root: Path,
    output_dir: Path,
    core_protocol_path: Path,
    mixed_protocol_path: Path,
    rescue_report_path: Path,
) -> dict[str, Any]:
    core_output_dir = output_dir / "core_gsm8k"
    core_payload = build_paper_final_bundle(
        runs_root=runs_root,
        output_dir=core_output_dir,
        protocol_path=core_protocol_path,
    )
    rescue_payload = load_json(rescue_report_path)
    selected_svamp_mode = choose_svamp_mode(rescue_payload)

    core_status = str(core_payload.get("proof_status", "unknown"))
    core_claim_level = str(core_payload.get("claim_level", "unknown"))
    if core_status == "proof_ready":
        overall_state = "core_ready_with_svamp_boundary"
    elif core_status == "strong_support_not_proven":
        overall_state = "core_supportive_but_not_fully_ready"
    else:
        overall_state = "not_ready"

    problems = [
        "Current paper-final scalar-residualized PCA is not a stable broad claim package because the SVAMP slice fails asymmetrically.",
        "Llama+SVAMP loses predictive novelty under scalar residualization, so the mixed zero-shot package should not be gated by that slice.",
        "Qwen+SVAMP keeps predictive signal, but provenance routing is not consistently stronger than the best scalar trigger and hidden-probe remains competitive.",
    ]
    adopted_state = [
        "Keep the GSM8K core on the existing paper-final zero-shot configuration.",
        f"Move SVAMP to a boundary ablation and use `{selected_svamp_mode['mode']}` as the selected rescue configuration.",
        "Treat scalar residualization as a sensitivity result on SVAMP rather than as the default representation construction for the full package.",
    ]
    commands = [
        f"python3 scripts/final_state_report.py --runs-root {runs_root} --output-dir {output_dir}",
        "python3 scripts/proof_ready.py paper-final-report --protocol provenance_gsm8k/configs/proof_protocol_zeroshot_gsm8k_core.yaml --output-dir results/final_state/core_gsm8k",
        "python3 scripts/proof_ready.py plan --protocol provenance_gsm8k/configs/proof_protocol_final_state.yaml",
    ]

    return {
        "overall_state": overall_state,
        "core_status": core_status,
        "core_claim_level": core_claim_level,
        "core_protocol_path": str(core_protocol_path),
        "mixed_protocol_path": str(mixed_protocol_path),
        "rescue_report_path": str(rescue_report_path),
        "core_summary": core_payload,
        "selected_svamp_mode": selected_svamp_mode,
        "problems": problems,
        "adopted_state": adopted_state,
        "commands": commands,
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    core_summary = payload.get("core_summary", {}).get("summary", {})
    selected = payload.get("selected_svamp_mode", {})
    lines = [
        "# Final State Summary",
        "",
        f"- overall_state: `{payload.get('overall_state')}`",
        f"- core_status: `{payload.get('core_status')}`",
        f"- core_claim_level: `{payload.get('core_claim_level')}`",
        f"- core_protocol: `{payload.get('core_protocol_path')}`",
        f"- mixed_protocol: `{payload.get('mixed_protocol_path')}`",
        "",
        "## Problem",
        "",
    ]
    for item in payload.get("problems", []):
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Adopted State",
            "",
        ]
    )
    for item in payload.get("adopted_state", []):
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Core GSM8K",
            "",
            f"- mean_predictive_auc_gain: `{core_summary.get('mean_predictive_auc_gain')}`",
            f"- mean_predictive_accuracy_gain: `{core_summary.get('mean_predictive_accuracy_gain')}`",
            f"- mean_decode_trigger_vs_best_scalar: `{core_summary.get('mean_decode_trigger_vs_best_scalar')}`",
            f"- mean_decode_calls_ratio_vs_always_sc: `{core_summary.get('mean_decode_calls_ratio_vs_always_sc')}`",
            "",
            "## Selected SVAMP Boundary Mode",
            "",
            f"- mode: `{selected.get('mode')}`",
            f"- mean_predictive_pass_fraction: `{fmt(selected.get('mean_predictive_pass_fraction'))}`",
            f"- mean_decode_frontier_pass_fraction: `{fmt(selected.get('mean_decode_frontier_pass_fraction'))}`",
            f"- mean_predictive_auc_gain: `{fmt(selected.get('mean_predictive_auc_gain'))}`",
            f"- mean_predictive_accuracy_gain: `{fmt(selected.get('mean_predictive_accuracy_gain'))}`",
            f"- mean_decode_frontier_gain_over_best_scalar: `{fmt(selected.get('mean_decode_frontier_gain_over_best_scalar'))}`",
            f"- mean_router_auc_provenance: `{fmt(selected.get('mean_router_auc_provenance'))}`",
            f"- mean_hidden_probe_minus_provenance: `{fmt(selected.get('mean_hidden_probe_minus_provenance'))}`",
            "",
            "## Commands",
            "",
        ]
    )
    for command in payload.get("commands", []):
        lines.append(f"- `{command}`")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(ROOT / "provenance_gsm8k" / "outputs" / "runs"))
    ap.add_argument("--output-dir", default=str(ROOT / "results" / "final_state"))
    ap.add_argument(
        "--core-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_zeroshot_gsm8k_core.yaml"),
    )
    ap.add_argument(
        "--mixed-protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol_final_state.yaml"),
    )
    ap.add_argument(
        "--rescue-report",
        default=str(ROOT / "results" / "submission_rescue" / "submission_rescue_report.json"),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = build_final_state_payload(
        runs_root=Path(args.runs_root),
        output_dir=output_dir,
        core_protocol_path=Path(args.core_protocol),
        mixed_protocol_path=Path(args.mixed_protocol),
        rescue_report_path=Path(args.rescue_report),
    )
    save_json(output_dir / "final_state_summary.json", payload)
    write_markdown(output_dir / "final_state_summary.md", payload)

    print(f"[final-state] overall_state={payload['overall_state']}")
    print(f"[final-state] summary={output_dir / 'final_state_summary.md'}")


if __name__ == "__main__":
    main()
