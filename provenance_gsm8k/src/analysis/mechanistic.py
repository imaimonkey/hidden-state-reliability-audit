from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from provenance_gsm8k.src.analysis.router_models import safe_auc
from provenance_gsm8k.src.utils.io import save_json


def _scalar_failure_arrays(basis: dict[str, Any]) -> dict[str, np.ndarray]:
    scalars = basis.get("scalars", {}) or {}
    out = {}
    if "s1_margin_final" in scalars:
        out["scalar_margin"] = -np.asarray(scalars["s1_margin_final"], dtype=np.float32)
    if "s2_entropy_final" in scalars:
        out["scalar_entropy"] = np.asarray(scalars["s2_entropy_final"], dtype=np.float32)
    if "s3_answer_prob_final" in scalars:
        out["scalar_answer_prob"] = -np.asarray(scalars["s3_answer_prob_final"], dtype=np.float32)
    return out


def build_mechanistic_summary(
    raw_payload: dict[str, Any],
    basis: dict[str, Any],
    router_payload: dict[str, Any],
    decode: dict[str, Any],
    run_dir: Path,
    *,
    trace_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    records = list(raw_payload.get("records", []))
    sample_ids = np.asarray(basis.get("sample_ids", []), dtype=np.int64)
    correct = np.asarray(basis.get("correct", []), dtype=np.int64)
    wrong = 1 - correct
    id_to_record = {int(rec["sample_id"]): rec for rec in records}
    id_to_index = {int(sample_id): int(i) for i, sample_id in enumerate(sample_ids)}

    router_families = router_payload.get("families", {}) or {}
    provenance_score = np.asarray(
        (router_families.get("scalar_plus_provenance", {}) or {}).get("failure_score", []),
        dtype=np.float32,
    )
    hidden_probe_score = np.asarray(
        (router_families.get("hidden_probe", {}) or {}).get("failure_score", []),
        dtype=np.float32,
    )
    scalar_scores = _scalar_failure_arrays(basis)

    best_scalar_detector = str(decode.get("efficiency", {}).get("best_scalar_trigger_name") or "trigger_sc_scalar_margin")
    best_scalar_key = best_scalar_detector.removeprefix("trigger_sc_")
    best_scalar_score = scalar_scores.get(best_scalar_key, np.asarray([], dtype=np.float32))

    error_types = sorted({str(rec.get("error_type", "unknown")) for rec in records})
    per_error_type_auc = []
    for error_type in error_types:
        mask = np.asarray(
            [1 if str(rec.get("error_type", "unknown")) == error_type else 0 for rec in records],
            dtype=np.int64,
        )
        eval_mask = (mask == 1) | (correct == 1)
        yy = mask[eval_mask]
        if yy.size == 0 or len(np.unique(yy)) < 2:
            continue
        per_error_type_auc.append(
            {
                "error_type": error_type,
                "n_error": int(np.sum(mask)),
                "auc": {
                    "provenance": (
                        None
                        if provenance_score.size == 0
                        else safe_auc(yy, provenance_score[eval_mask])
                    ),
                    "hidden_probe": (
                        None
                        if hidden_probe_score.size == 0
                        else safe_auc(yy, hidden_probe_score[eval_mask])
                    ),
                    "best_scalar": (
                        None
                        if best_scalar_score.size == 0
                        else safe_auc(yy, best_scalar_score[eval_mask])
                    ),
                },
            }
        )

    error_taxonomy = {
        "error_type_counts": {
            error_type: int(np.sum([1 for rec in records if str(rec.get("error_type", "unknown")) == error_type]))
            for error_type in error_types
        },
        "per_error_type_auc": per_error_type_auc,
    }

    exemplars = []
    for row in trace_rows:
        sample_id = int(row["sample_id"])
        record = id_to_record.get(sample_id, {})
        sample_index = id_to_index.get(sample_id)
        if sample_index is None:
            continue
        prov_flag = bool((row.get("trigger_flags", {}) or {}).get("trigger_sc_provenance"))
        hidden_flag = bool((row.get("trigger_flags", {}) or {}).get("trigger_sc_hidden_probe"))
        scalar_flag = bool((row.get("trigger_flags", {}) or {}).get(best_scalar_detector))
        if prov_flag == scalar_flag and prov_flag == hidden_flag:
            continue
        exemplars.append(
            {
                "sample_id": sample_id,
                "question": record.get("question"),
                "gold_answer": row.get("gold_answer"),
                "baseline_pred": row.get("baseline_pred"),
                "error_type": row.get("error_type"),
                "correct": bool(row.get("baseline_correct")),
                "trigger_flags": {
                    "provenance": prov_flag,
                    "hidden_probe": hidden_flag,
                    "best_scalar": scalar_flag,
                },
                "failure_scores": {
                    "provenance": None if provenance_score.size == 0 else float(provenance_score[sample_index]),
                    "hidden_probe": (
                        None if hidden_probe_score.size == 0 else float(hidden_probe_score[sample_index])
                    ),
                    "best_scalar": (
                        None if best_scalar_score.size == 0 else float(best_scalar_score[sample_index])
                    ),
                },
                "sampled_preds": list(row.get("sampled_preds", []))[:3],
            }
        )

    exemplars = sorted(
        exemplars,
        key=lambda item: abs(float(item["failure_scores"]["provenance"] or 0.0) - float(item["failure_scores"]["best_scalar"] or 0.0)),
        reverse=True,
    )[:12]

    disagreement_counts = {
        "provenance_vs_best_scalar": int(
            np.sum(
                [
                    bool((row.get("trigger_flags", {}) or {}).get("trigger_sc_provenance"))
                    != bool((row.get("trigger_flags", {}) or {}).get(best_scalar_detector))
                    for row in trace_rows
                ]
            )
        ),
        "provenance_vs_hidden_probe": int(
            np.sum(
                [
                    bool((row.get("trigger_flags", {}) or {}).get("trigger_sc_provenance"))
                    != bool((row.get("trigger_flags", {}) or {}).get("trigger_sc_hidden_probe"))
                    for row in trace_rows
                ]
            )
        ),
    }

    summary = {
        "best_scalar_detector": best_scalar_detector,
        "router_family_auc_wrong_answer": {
            "provenance": (router_families.get("scalar_plus_provenance", {}) or {}).get("summary", {}).get("crossfit_auc_wrong_answer"),
            "hidden_probe": (router_families.get("hidden_probe", {}) or {}).get("summary", {}).get("crossfit_auc_wrong_answer"),
            "best_scalar": safe_auc(wrong, best_scalar_score),
        },
        "per_error_type_auc": per_error_type_auc,
        "disagreement_counts": disagreement_counts,
        "n_exemplars": int(len(exemplars)),
        "exemplars": exemplars,
        "artifacts": {
            "error_taxonomy": str(run_dir / "error_taxonomy.json"),
        },
    }
    save_json(run_dir / "error_taxonomy.json", error_taxonomy)
    save_json(run_dir / "mechanistic_summary.json", summary)
    return summary
