from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import json

from provenance_gsm8k.src.decompose.supervised_basis import quantile_bin_assign
from provenance_gsm8k.src.model.runner import ModelRunner
from provenance_gsm8k.src.utils.io import load_pickle, save_json, save_jsonl
from provenance_gsm8k.src.utils.metrics import entropy_from_logits, margin_from_logits, numeric_equal, parse_final_answer


def _anchor_prefix(response: str, anchor_phrase: str) -> str:
    if anchor_phrase in response:
        at = response.rfind(anchor_phrase)
        return response[: at + len(anchor_phrase)]
    trimmed = response.strip()
    if trimmed.endswith(anchor_phrase):
        return trimmed
    return f"{trimmed}\n{anchor_phrase}"


def _basis_layer_slices(basis: dict[str, Any]) -> list[tuple[int, slice]]:
    layers = list((basis.get("meta", {}) or {}).get("layers", []))
    feature_dim = int((basis.get("meta", {}) or {}).get("feature_dim", 0))
    if not layers or feature_dim <= 0 or feature_dim % len(layers) != 0:
        raise RuntimeError("Could not infer per-layer hidden dimension for intervention.")
    width = feature_dim // len(layers)
    return [(int(layer), slice(i * width, (i + 1) * width)) for i, layer in enumerate(layers)]


def _collect_last_hidden_vector(pack, basis: dict[str, Any]) -> np.ndarray:
    parts = []
    for layer, _ in _basis_layer_slices(basis):
        parts.append(pack.hidden_states[layer + 1][0, -1].detach().cpu().float().numpy())
    return np.concatenate(parts, axis=0).astype(np.float32)


def _provenance_direction_from_basis(basis: dict[str, Any], *, seed: int) -> dict[str, Any]:
    pca = basis.get("pca", {}) or {}
    coords = np.asarray(pca.get("coords", []), dtype=np.float32)
    correct = np.asarray(basis.get("correct", []), dtype=np.int64)
    wrong = 1 - correct
    if coords.ndim != 2 or coords.shape[0] != len(correct):
        raise RuntimeError("Invalid PCA basis for intervention.")

    if np.any(wrong == 1) and np.any(correct == 1):
        coord_dir = coords[wrong == 1].mean(axis=0) - coords[correct == 1].mean(axis=0)
    else:
        coord_dir = np.zeros((coords.shape[1],), dtype=np.float32)
        coord_dir[0] = 1.0
    coord_norm = float(np.linalg.norm(coord_dir))
    if coord_norm <= 1e-8:
        coord_dir = np.zeros((coords.shape[1],), dtype=np.float32)
        coord_dir[0] = 1.0
        coord_norm = 1.0
    coord_dir = (coord_dir / coord_norm).astype(np.float32)

    components = np.asarray(pca.get("components", []), dtype=np.float32)
    std = np.asarray(pca.get("std", []), dtype=np.float32)
    hidden_dir = std * (components @ coord_dir)
    hidden_norm = float(np.linalg.norm(hidden_dir))
    if hidden_norm <= 1e-8:
        raise RuntimeError("Degenerate provenance direction for intervention.")
    hidden_dir = (hidden_dir / hidden_norm).astype(np.float32)

    rng = np.random.default_rng(int(seed) + 1701)
    random_dir = rng.normal(size=hidden_dir.shape).astype(np.float32)
    random_dir = random_dir / max(float(np.linalg.norm(random_dir)), 1e-8)

    random_orth = rng.normal(size=hidden_dir.shape).astype(np.float32)
    random_orth = random_orth - float(np.dot(random_orth, hidden_dir)) * hidden_dir
    random_orth = random_orth / max(float(np.linalg.norm(random_orth)), 1e-8)

    shuffled = rng.permutation(correct)
    shuffled_wrong = 1 - shuffled
    if np.any(shuffled_wrong == 1) and np.any(shuffled == 1):
        shuffled_coord = coords[shuffled_wrong == 1].mean(axis=0) - coords[shuffled == 1].mean(axis=0)
    else:
        shuffled_coord = rng.normal(size=(coords.shape[1],)).astype(np.float32)
    shuffled_coord = shuffled_coord / max(float(np.linalg.norm(shuffled_coord)), 1e-8)
    shuffled_hidden = std * (components @ shuffled_coord)
    shuffled_hidden = shuffled_hidden / max(float(np.linalg.norm(shuffled_hidden)), 1e-8)

    baseline_scores = np.asarray(coords @ coord_dir, dtype=np.float32)
    layer_slices = _basis_layer_slices(basis)

    def split_direction(direction: np.ndarray) -> dict[int, np.ndarray]:
        return {layer: direction[sli].astype(np.float32) for layer, sli in layer_slices}

    return {
        "coord_direction": coord_dir,
        "baseline_scores": baseline_scores,
        "directions": {
            "provenance_positive": split_direction(hidden_dir),
            "provenance_negative": split_direction(-hidden_dir),
            "random_direction": split_direction(random_dir),
            "same_norm_non_provenance_direction": split_direction(random_orth),
            "shuffled_label_direction": split_direction(shuffled_hidden.astype(np.float32)),
        },
    }


def _score_hidden_vector(hidden_vector: np.ndarray, basis: dict[str, Any], coord_direction: np.ndarray) -> float:
    pca = basis.get("pca", {}) or {}
    mean = np.asarray(pca.get("mean", []), dtype=np.float32)
    std = np.asarray(pca.get("std", []), dtype=np.float32)
    components = np.asarray(pca.get("components", []), dtype=np.float32)
    std = np.where(np.abs(std) < 1e-6, 1.0, std)
    z = (np.asarray(hidden_vector, dtype=np.float32) - mean) / std
    coords = z @ components
    return float(coords @ np.asarray(coord_direction, dtype=np.float32))


def _prefix_pack_metrics(pack, basis: dict[str, Any], coord_direction: np.ndarray) -> dict[str, float]:
    logits = pack.logits[0, -1].detach().float().cpu().numpy()
    hidden_vector = _collect_last_hidden_vector(pack, basis)
    return {
        "margin": float(margin_from_logits(logits)),
        "entropy": float(entropy_from_logits(logits)),
        "failure_score": _score_hidden_vector(hidden_vector, basis, coord_direction),
    }


def _selection_from_bins(
    raw_payload: dict[str, Any],
    basis: dict[str, Any],
    scalar_key: str,
    *,
    n_bins: int,
    max_samples_per_bin: int,
    seed: int,
) -> list[dict[str, Any]]:
    records = list(raw_payload.get("records", []))
    by_sample_id = {int(rec["sample_id"]): rec for rec in records}
    sample_ids = np.asarray(basis.get("sample_ids", []), dtype=np.int64)
    scalar_values = np.asarray((basis.get("scalars", {}) or {}).get(scalar_key, []), dtype=np.float32)
    finite_fill = float(np.nanmedian(scalar_values[np.isfinite(scalar_values)])) if np.any(np.isfinite(scalar_values)) else 0.0
    scalar_values = np.nan_to_num(scalar_values, nan=finite_fill, posinf=finite_fill, neginf=finite_fill)
    bins, _ = quantile_bin_assign(scalar_values, n_bins=n_bins)

    rng = np.random.default_rng(int(seed) + 2718)
    chosen = []
    for bin_id in sorted(np.unique(bins)):
        idx = np.where(bins == bin_id)[0]
        if idx.size == 0:
            continue
        idx = idx.copy()
        rng.shuffle(idx)
        for row_idx in idx[: max_samples_per_bin]:
            sample_id = int(sample_ids[row_idx])
            record = by_sample_id.get(sample_id)
            if record is None:
                continue
            chosen.append(
                {
                    "sample_id": sample_id,
                    "basis_index": int(row_idx),
                    "bin_id": int(bin_id),
                    "scalar_value": float(scalar_values[row_idx]),
                    "record": record,
                }
            )
    return chosen


def run_intervention_suite(
    run_dir: Path,
    protocol: dict[str, Any],
    *,
    skip_existing: bool = False,
) -> dict[str, Any]:
    summary_path = run_dir / "intervention_summary.json"
    curves_path = run_dir / "intervention_curves.json"
    examples_path = run_dir / "intervention_examples.jsonl"
    if skip_existing and summary_path.exists() and curves_path.exists() and examples_path.exists():
        return json.loads(summary_path.read_text(encoding="utf-8"))

    cfg = json.loads((run_dir / "config.snapshot.json").read_text(encoding="utf-8"))
    raw_payload = load_pickle(run_dir / "raw.pkl")
    basis = load_pickle(run_dir / "basis.pkl")

    selection_cfg = protocol.get("selection", {}) or {}
    bin_cfg = protocol.get("matched_scalar_bins", {}) or {}
    scalar_keys = list(bin_cfg.get("scalar_keys", ["s1_margin_final"]))
    scalar_key = next((key for key in scalar_keys if key in (basis.get("scalars", {}) or {})), scalar_keys[0])
    n_bins = int(bin_cfg.get("n_bins", 20))
    max_samples_per_bin = int(selection_cfg.get("max_samples_per_bin", 6))
    intervention_scale = float(protocol.get("scale", 1.0))
    intervention_max_new_tokens = int(protocol.get("max_new_tokens", 64))
    threshold_quantile = float(protocol.get("threshold_quantile", 0.65))

    runner = ModelRunner(cfg)
    direction_payload = _provenance_direction_from_basis(basis, seed=int(cfg.get("seed", 42)))
    coord_direction = np.asarray(direction_payload["coord_direction"], dtype=np.float32)
    threshold = float(np.quantile(np.asarray(direction_payload["baseline_scores"], dtype=np.float32), threshold_quantile))

    chosen = _selection_from_bins(
        raw_payload,
        basis,
        scalar_key,
        n_bins=n_bins,
        max_samples_per_bin=max_samples_per_bin,
        seed=int(cfg.get("seed", 42)),
    )

    anchor_phrase = str((cfg.get("prompt", {}) or {}).get("anchor_phrase", "Therefore, the answer is "))
    direction_maps = dict(direction_payload["directions"])
    direction_rows = {name: [] for name in direction_maps}
    example_rows = []

    for item in chosen:
        record = item["record"]
        prompt = runner.build_prompt(
            str(record["question"]),
            verifier=verifier_name,
            dataset_name=dataset_name,
        )
        prefix = prompt + _anchor_prefix(str(record.get("generated_text", "")), anchor_phrase)
        verifier_name = str(record.get("verifier_name") or "numeric")
        dataset_name = str(record.get("dataset_name") or cfg.get("dataset", {}).get("name", ""))
        gold_answer = str(record.get("gold_answer", "NULL"))

        baseline_pack = runner.forward_text(prefix)
        baseline_metrics = _prefix_pack_metrics(baseline_pack, basis, coord_direction)
        baseline_trigger = bool(baseline_metrics["failure_score"] >= threshold)

        sample_row = {
            "sample_id": int(item["sample_id"]),
            "bin_id": int(item["bin_id"]),
            "scalar_key": scalar_key,
            "scalar_value": float(item["scalar_value"]),
            "baseline_answer": str(record.get("final_answer", "NULL")),
            "gold_answer": gold_answer,
            "baseline_prefix_metrics": baseline_metrics,
            "baseline_trigger": baseline_trigger,
            "directions": {},
        }

        for direction_name, direction_by_layer in direction_maps.items():
            steered_pack = runner.forward_text_with_steering(prefix, direction_by_layer=direction_by_layer, scale=intervention_scale)
            steered_metrics = _prefix_pack_metrics(steered_pack, basis, coord_direction)
            answer_text, _ = runner.generate_with_steering(
                prefix,
                direction_by_layer=direction_by_layer,
                scale=intervention_scale,
                max_new_tokens=intervention_max_new_tokens,
                do_sample=False,
                temperature=0.0,
                top_p=1.0,
                top_k=50,
            )
            pred = parse_final_answer(answer_text, verifier=verifier_name, dataset_name=dataset_name)
            is_correct = bool(numeric_equal(pred, gold_answer, verifier=verifier_name, dataset_name=dataset_name))
            direction_result = {
                "pred": pred,
                "correct": is_correct,
                "trigger": bool(steered_metrics["failure_score"] >= threshold),
                "failure_score": float(steered_metrics["failure_score"]),
                "margin": float(steered_metrics["margin"]),
                "entropy": float(steered_metrics["entropy"]),
                "margin_delta": float(steered_metrics["margin"] - baseline_metrics["margin"]),
                "entropy_delta": float(steered_metrics["entropy"] - baseline_metrics["entropy"]),
                "failure_score_delta": float(steered_metrics["failure_score"] - baseline_metrics["failure_score"]),
            }
            sample_row["directions"][direction_name] = direction_result
            direction_rows[direction_name].append(
                {
                    "sample_id": int(item["sample_id"]),
                    "bin_id": int(item["bin_id"]),
                    "correct": is_correct,
                    "trigger": bool(direction_result["trigger"]),
                    "failure_score_delta": float(direction_result["failure_score_delta"]),
                    "margin_delta": float(direction_result["margin_delta"]),
                    "entropy_delta": float(direction_result["entropy_delta"]),
                }
            )
        example_rows.append(sample_row)

    curves = []
    summary_directions = {}
    for direction_name, rows in direction_rows.items():
        if not rows:
            continue
        accuracy = float(np.mean([1.0 if row["correct"] else 0.0 for row in rows]))
        trigger_rate = float(np.mean([1.0 if row["trigger"] else 0.0 for row in rows]))
        mean_score_shift = float(np.mean([row["failure_score_delta"] for row in rows]))
        mean_margin_delta = float(np.mean([row["margin_delta"] for row in rows]))
        mean_entropy_delta = float(np.mean([row["entropy_delta"] for row in rows]))
        payload = {
            "accuracy": accuracy,
            "trigger_rate": trigger_rate,
            "mean_failure_score_delta": mean_score_shift,
            "mean_margin_delta": mean_margin_delta,
            "mean_entropy_delta": mean_entropy_delta,
            "n": int(len(rows)),
        }
        summary_directions[direction_name] = payload
        curves.append({"direction": direction_name, **payload})

    monotonic = {}
    if "provenance_positive" in summary_directions and "provenance_negative" in summary_directions:
        monotonic = {
            "trigger_rate_shift": float(summary_directions["provenance_positive"]["trigger_rate"])
            >= float(summary_directions["provenance_negative"]["trigger_rate"]),
            "failure_score_shift": float(summary_directions["provenance_positive"]["mean_failure_score_delta"])
            >= float(summary_directions["provenance_negative"]["mean_failure_score_delta"]),
            "accuracy_shift": float(summary_directions["provenance_positive"]["accuracy"])
            <= float(summary_directions["provenance_negative"]["accuracy"]),
        }

    summary = {
        "run_name": run_dir.name,
        "dataset_name": cfg.get("dataset", {}).get("name"),
        "model_path": cfg.get("model", {}).get("model_path"),
        "seed": int(cfg.get("seed", 42)),
        "scalar_key": scalar_key,
        "threshold_quantile": threshold_quantile,
        "provenance_threshold": threshold,
        "selected_samples": int(len(example_rows)),
        "directions": summary_directions,
        "monotonic_checks": monotonic,
        "artifacts": {
            "curves": str(curves_path),
            "examples": str(examples_path),
        },
    }
    save_json(summary_path, summary)
    save_json(curves_path, {"rows": curves, "scalar_key": scalar_key, "selected_samples": int(len(example_rows))})
    save_jsonl(examples_path, example_rows)
    return summary
