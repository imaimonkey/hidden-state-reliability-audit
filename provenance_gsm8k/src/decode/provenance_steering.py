from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from provenance_gsm8k.src.analysis.router_models import (
    build_risk_coverage_curve,
    evaluate_budget_rows,
    fit_router_families,
    safe_auc,
    summarize_router_payload,
)
from provenance_gsm8k.src.decode.sample_cache import (
    base_decode_sample_rows,
    decode_sample_cache_enabled,
    find_decode_sample_cache_candidate,
    load_decode_sample_cache_rows,
    write_decode_sample_cache,
)
from provenance_gsm8k.src.model.runner import ModelRunner
from provenance_gsm8k.src.utils.io import load_pickle, load_yaml, save_json, save_jsonl
from provenance_gsm8k.src.utils.metrics import numeric_equal, parse_final_answer
from provenance_gsm8k.src.utils.seed import set_seed

PRIMARY_STRATEGY = "trigger_sc_provenance"
HIDDEN_PROBE_STRATEGY = "trigger_sc_hidden_probe"
SCALAR_STRATEGIES = (
    "trigger_sc_scalar_margin",
    "trigger_sc_scalar_entropy",
    "trigger_sc_scalar_answer_prob",
)


def _majority_answer(texts: list[str]) -> str:
    counts = Counter(str(text) for text in texts)
    if not counts:
        return "NULL"
    return counts.most_common(1)[0][0]


def _accuracy(
    preds: list[str],
    golds: list[str],
    *,
    verifiers: list[str | None] | None = None,
    dataset_names: list[str | None] | None = None,
) -> float:
    if not preds:
        return 0.0
    verifiers = verifiers or [None] * len(preds)
    dataset_names = dataset_names or [None] * len(preds)
    ok = [
        1.0 if numeric_equal(p, g, verifier=verifier, dataset_name=dataset_name) else 0.0
        for p, g, verifier, dataset_name in zip(preds, golds, verifiers, dataset_names)
    ]
    return float(np.mean(ok))


def _strategy_majority(base_pred: str, sampled_preds: list[str], trigger: bool, n_samples: int) -> str:
    preds = [base_pred]
    if trigger and n_samples > 1:
        preds.extend(sampled_preds[: max(0, n_samples - 1)])
    return _majority_answer(preds)


def _safe_quantile(values: np.ndarray, q: float) -> float:
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(np.quantile(arr, q))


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


def _calibrate_scalar_thresholds(
    basis: dict[str, Any],
    fold_payload: dict[str, Any],
    threshold_quantiles: list[float],
) -> dict[str, dict[str, np.ndarray]]:
    failure_arrays = _scalar_failure_arrays(basis)
    n = len(basis.get("correct", []))
    fold_ids = np.asarray(fold_payload.get("fold_ids", []), dtype=np.int64)
    split_meta = fold_payload.get("split_meta", {}) or {}
    out = {
        name: {
            f"{float(q):.2f}": np.full((n,), np.nan, dtype=np.float32)
            for q in threshold_quantiles
        }
        for name in failure_arrays
    }
    for assignment in split_meta.get("assignments", []):
        eval_fold = int(assignment["eval_fold"])
        calibration_fold = int(assignment["calibration_fold"])
        eval_idx = np.where(fold_ids == eval_fold)[0]
        calib_idx = np.where(fold_ids == calibration_fold)[0]
        for scalar_name, failure_score in failure_arrays.items():
            calib_scores = failure_score[calib_idx]
            for q in threshold_quantiles:
                threshold = _safe_quantile(calib_scores, float(q))
                out[scalar_name][f"{float(q):.2f}"][eval_idx] = threshold
    return out


def _resolve_primary_quantile(dec_cfg: dict[str, Any], threshold_quantiles: list[float]) -> float:
    primary = float(dec_cfg.get("threshold_quantile", 0.65))
    if threshold_quantiles:
        if all(abs(float(q) - primary) > 1e-9 for q in threshold_quantiles):
            threshold_quantiles.append(primary)
            threshold_quantiles.sort()
    return primary


def _build_sample_rows(
    raw_payload: dict[str, Any],
    cfg: dict[str, Any],
    run_dir: Path,
    *,
    eval_limit: int,
    n_always: int,
    n_trigger: int,
) -> list[dict[str, Any]]:
    records = list(raw_payload.get("records", []))
    if eval_limit > 0:
        records = records[:eval_limit]
    extra_sample_count = max(max(0, n_always - 1), max(0, n_trigger - 1))
    if extra_sample_count <= 0:
        return base_decode_sample_rows(raw_payload, eval_limit=eval_limit)

    if decode_sample_cache_enabled(cfg):
        local_cached = load_decode_sample_cache_rows(
            cfg,
            run_dir=run_dir,
            raw_payload=raw_payload,
            required_extra_count=extra_sample_count,
            eval_limit=eval_limit,
        )
        if local_cached is not None:
            _, record, source_artifact = local_cached
            print(f"[decode-sample-cache] local reuse: {record.get('source_run_dir')} ({source_artifact})")
            return local_cached[0]

        external_cached = find_decode_sample_cache_candidate(
            cfg,
            run_dir=run_dir,
            raw_payload=raw_payload,
            required_extra_count=extra_sample_count,
            eval_limit=eval_limit,
        )
        if external_cached is not None:
            source_run_dir, rows, _, source_artifact = external_cached
            write_decode_sample_cache(
                cfg,
                run_dir=run_dir,
                rows=rows,
                source_run_dir=source_run_dir,
                reuse_mode=f"reused_{source_artifact}",
                source_artifact=source_artifact,
            )
            print(f"[decode-sample-cache] reused from {source_run_dir} ({source_artifact})")
            return rows

    runner = ModelRunner(cfg)
    dec_cfg = cfg["decode"]
    trigger_temp = float(dec_cfg.get("trigger_temperature", 0.7))
    max_new_tokens = int(dec_cfg.get("max_new_tokens", 256))
    top_p = float(dec_cfg.get("top_p", 1.0))
    top_k = int(dec_cfg.get("top_k", 50))
    sample_rows = []
    for rec in tqdm(records, desc="decode_sampling"):
        verifier_name = rec.get("verifier_name")
        dataset_name = rec.get("dataset_name")
        prompt = runner.build_prompt(
            rec["question"],
            verifier=verifier_name,
            dataset_name=dataset_name,
        )
        sampled_texts = []
        sampled_preds = []
        for _ in range(extra_sample_count):
            text, _ = runner.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=max(trigger_temp, 1e-5),
                top_p=top_p,
                top_k=top_k,
            )
            sampled_texts.append(text)
            sampled_preds.append(parse_final_answer(text, verifier=verifier_name, dataset_name=dataset_name))
        sample_rows.append(
            {
                "sample_id": int(rec["sample_id"]),
                "question": rec["question"],
                "gold_answer": rec["gold_answer"],
                "verifier_name": verifier_name,
                "dataset_name": dataset_name,
                "base_text": rec["generated_text"],
                "base_pred": str(
                    rec.get("final_answer")
                    or parse_final_answer(rec.get("generated_text", ""), verifier=verifier_name, dataset_name=dataset_name)
                ),
                "sampled_texts": sampled_texts,
                "sampled_preds": sampled_preds,
                "scalars": dict(rec.get("scalars", {})),
                "error_type": rec.get("error_type"),
            }
        )
    if decode_sample_cache_enabled(cfg):
        write_decode_sample_cache(
            cfg,
            run_dir=run_dir,
            rows=sample_rows,
            source_run_dir=run_dir,
            reuse_mode="fresh",
        )
    return sample_rows


def _evaluate_strategy(
    sample_rows: list[dict[str, Any]],
    trigger_flags: list[bool],
    *,
    strategy_name: str,
    n_trigger: int,
    n_always: int,
) -> tuple[list[str], int]:
    preds = []
    calls = 0
    for row, trigger in zip(sample_rows, trigger_flags):
        base_pred = str(row["base_pred"])
        sampled_preds = list(row["sampled_preds"])
        if strategy_name == "baseline_single":
            preds.append(base_pred)
            calls += 1
            continue
        if strategy_name == "sample_single":
            preds.append(sampled_preds[0] if sampled_preds else base_pred)
            calls += 1
            continue
        if strategy_name == "always_sc":
            preds.append(_strategy_majority(base_pred, sampled_preds, True, n_always))
            calls += max(1, n_always)
            continue
        if strategy_name == "temp_steer":
            preds.append(sampled_preds[0] if trigger and sampled_preds else base_pred)
            calls += 1 + (1 if trigger and sampled_preds else 0)
            continue
        preds.append(_strategy_majority(base_pred, sampled_preds, trigger, n_trigger))
        calls += 1 + (max(0, n_trigger - 1) if trigger else 0)
    return preds, calls


def _summarize_primary_thresholds(
    family_thresholds: dict[str, np.ndarray],
    sample_indices: list[int],
) -> dict[str, float]:
    out = {}
    for key, values in family_thresholds.items():
        arr = np.asarray(values, dtype=np.float32)[sample_indices]
        arr = arr[np.isfinite(arr)]
        out[key] = float(np.mean(arr)) if arr.size else 0.0
    return out


def _best_accuracy_under_calls(rows: list[dict[str, Any]], max_calls: float) -> float | None:
    eligible = [
        float(row["accuracy"])
        for row in rows
        if row.get("accuracy") is not None and float(row.get("avg_calls_per_sample", float("inf"))) <= float(max_calls) + 1e-12
    ]
    return max(eligible) if eligible else None


def _envelope_accuracy(rows: list[dict[str, Any]], budget: float) -> float | None:
    return _best_accuracy_under_calls(rows, budget)


def _frontier_gain_summary(
    provenance_rows: list[dict[str, Any]],
    scalar_rows: list[dict[str, Any]],
    *,
    primary_quantile: float,
) -> dict[str, Any]:
    if not provenance_rows or not scalar_rows:
        return {
            "primary_matched_budget_gain": None,
            "primary_matched_budget_scalar_accuracy": None,
            "frontier_gain_over_best_scalar": None,
            "frontier_area_gain_over_best_scalar": None,
            "frontier_positive_budget_fraction": None,
            "best_row": None,
        }

    provenance_rows = sorted(provenance_rows, key=lambda row: (float(row["avg_calls_per_sample"]), -float(row["accuracy"])))
    scalar_rows = sorted(scalar_rows, key=lambda row: (float(row["avg_calls_per_sample"]), -float(row["accuracy"])))
    comparison_rows = []
    primary_row = None
    for row in provenance_rows:
        scalar_best = _best_accuracy_under_calls(scalar_rows, float(row["avg_calls_per_sample"]))
        if scalar_best is None:
            continue
        gain = float(row["accuracy"]) - float(scalar_best)
        enriched = {
            **row,
            "matched_budget_best_scalar_accuracy": float(scalar_best),
            "matched_budget_gain_over_best_scalar": float(gain),
        }
        comparison_rows.append(enriched)
        if abs(float(row.get("threshold_quantile", primary_quantile)) - float(primary_quantile)) <= 1e-9:
            primary_row = enriched

    if not comparison_rows:
        return {
            "primary_matched_budget_gain": None,
            "primary_matched_budget_scalar_accuracy": None,
            "frontier_gain_over_best_scalar": None,
            "frontier_area_gain_over_best_scalar": None,
            "frontier_positive_budget_fraction": None,
            "best_row": None,
        }

    best_row = max(
        comparison_rows,
        key=lambda row: (
            float(row["matched_budget_gain_over_best_scalar"]),
            float(row["accuracy"]),
            -float(row["avg_calls_per_sample"]),
        ),
    )
    all_calls = sorted(
        {
            float(row["avg_calls_per_sample"])
            for row in provenance_rows + scalar_rows
            if row.get("avg_calls_per_sample") is not None
        }
    )
    if not all_calls:
        area_gain = None
        positive_fraction = None
    else:
        budget_grid = np.linspace(min(all_calls), max(all_calls), 41)
        diffs = []
        for budget in budget_grid:
            prov_acc = _envelope_accuracy(provenance_rows, float(budget))
            scalar_acc = _envelope_accuracy(scalar_rows, float(budget))
            if prov_acc is None or scalar_acc is None:
                continue
            diffs.append(float(prov_acc - scalar_acc))
        area_gain = float(np.mean(diffs)) if diffs else None
        positive_fraction = float(np.mean(np.asarray(diffs) > 0.0)) if diffs else None

    return {
        "primary_matched_budget_gain": None if primary_row is None else float(primary_row["matched_budget_gain_over_best_scalar"]),
        "primary_matched_budget_scalar_accuracy": None if primary_row is None else float(primary_row["matched_budget_best_scalar_accuracy"]),
        "frontier_gain_over_best_scalar": float(best_row["matched_budget_gain_over_best_scalar"]),
        "frontier_area_gain_over_best_scalar": area_gain,
        "frontier_positive_budget_fraction": positive_fraction,
        "best_row": {
            "threshold_quantile": float(best_row["threshold_quantile"]),
            "accuracy": float(best_row["accuracy"]),
            "avg_calls_per_sample": float(best_row["avg_calls_per_sample"]),
            "matched_budget_best_scalar_accuracy": float(best_row["matched_budget_best_scalar_accuracy"]),
            "matched_budget_gain_over_best_scalar": float(best_row["matched_budget_gain_over_best_scalar"]),
        },
    }


def run_decode_ablation(
    basis: dict[str, Any],
    cfg: dict[str, Any],
    run_dir: Path,
    *,
    raw_payload: dict[str, Any] | None = None,
    router_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    set_seed(int(cfg.get("seed", 42)))
    raw_payload = raw_payload or load_pickle(run_dir / "raw.pkl")
    router_payload = router_payload or fit_router_families(basis, raw_payload, cfg, run_dir)
    save_json(run_dir / "router_models_summary.json", summarize_router_payload(router_payload))

    dec_cfg = cfg["decode"]
    n_trigger = max(2, int(dec_cfg.get("trigger_samples", 3)))
    n_always = max(2, int(dec_cfg.get("always_sc_samples", 3)))
    eval_limit = int(dec_cfg.get("eval_limit", 500))
    threshold_quantiles = [float(q) for q in router_payload.get("threshold_quantiles", [])]
    primary_quantile = _resolve_primary_quantile(dec_cfg, threshold_quantiles)
    q_key_primary = f"{primary_quantile:.2f}"

    family_payloads = router_payload.get("families", {}) or {}
    provenance_payload = family_payloads.get("scalar_plus_provenance")
    if provenance_payload is None:
        raise RuntimeError("scalar_plus_provenance router is required for long-paper decode")
    fold_payload = family_payloads.get("scalar_only") or provenance_payload
    scalar_thresholds = _calibrate_scalar_thresholds(basis, fold_payload, threshold_quantiles)
    scalar_failures = _scalar_failure_arrays(basis)

    sample_rows = _build_sample_rows(
        raw_payload,
        cfg,
        run_dir,
        eval_limit=eval_limit,
        n_always=n_always,
        n_trigger=n_trigger,
    )
    sample_id_to_index = {
        int(sample_id): int(i)
        for i, sample_id in enumerate(np.asarray(basis.get("sample_ids", []), dtype=np.int64))
    }
    sample_indices = [sample_id_to_index[int(row["sample_id"])] for row in sample_rows]
    golds = [str(row["gold_answer"]) for row in sample_rows]
    verifiers = [None if row.get("verifier_name") is None else str(row.get("verifier_name")) for row in sample_rows]
    dataset_names = [None if row.get("dataset_name") is None else str(row.get("dataset_name")) for row in sample_rows]

    provenance_failure = np.asarray(provenance_payload.get("failure_score", []), dtype=np.float32)
    provenance_thresholds = provenance_payload.get("thresholds", {}) or {}
    hidden_probe_payload = family_payloads.get("hidden_probe")
    hidden_probe_failure = (
        np.asarray(hidden_probe_payload.get("failure_score", []), dtype=np.float32)
        if hidden_probe_payload is not None
        else None
    )
    hidden_probe_thresholds = (hidden_probe_payload or {}).get("thresholds", {}) or {}

    primary_trigger_map: dict[str, list[bool]] = {
        PRIMARY_STRATEGY: [],
        HIDDEN_PROBE_STRATEGY: [],
        "trigger_sc_scalar_margin": [],
        "trigger_sc_scalar_entropy": [],
        "trigger_sc_scalar_answer_prob": [],
    }
    trace_rows: list[dict[str, Any]] = []

    for sample_index, row in zip(sample_indices, sample_rows):
        primary_trigger_map[PRIMARY_STRATEGY].append(
            bool(provenance_failure[sample_index] >= provenance_thresholds[q_key_primary][sample_index])
        )
        if hidden_probe_failure is not None and q_key_primary in hidden_probe_thresholds:
            primary_trigger_map[HIDDEN_PROBE_STRATEGY].append(
                bool(hidden_probe_failure[sample_index] >= hidden_probe_thresholds[q_key_primary][sample_index])
            )
        else:
            primary_trigger_map[HIDDEN_PROBE_STRATEGY].append(False)
        for scalar_name in ("scalar_margin", "scalar_entropy", "scalar_answer_prob"):
            strategy_name = f"trigger_sc_{scalar_name}"
            failure_array = scalar_failures.get(scalar_name)
            threshold_array = (scalar_thresholds.get(scalar_name, {}) or {}).get(q_key_primary)
            if failure_array is None or threshold_array is None:
                primary_trigger_map[strategy_name].append(False)
                continue
            primary_trigger_map[strategy_name].append(bool(failure_array[sample_index] >= threshold_array[sample_index]))

    provenance_trigger_rate = float(np.mean(primary_trigger_map[PRIMARY_STRATEGY])) if sample_rows else 0.0
    random_rng = np.random.default_rng(int(cfg.get("seed", 42)) + 1337)
    random_flags = [bool(random_rng.random() < provenance_trigger_rate) for _ in sample_rows]

    strategy_preds: dict[str, list[str]] = {}
    cost_calls: dict[str, int] = {}
    strategy_defs = {
        "baseline_single": [False for _ in sample_rows],
        "sample_single": [False for _ in sample_rows],
        "always_sc": [True for _ in sample_rows],
        PRIMARY_STRATEGY: primary_trigger_map[PRIMARY_STRATEGY],
        HIDDEN_PROBE_STRATEGY: primary_trigger_map[HIDDEN_PROBE_STRATEGY],
        "trigger_sc_scalar_margin": primary_trigger_map["trigger_sc_scalar_margin"],
        "trigger_sc_scalar_entropy": primary_trigger_map["trigger_sc_scalar_entropy"],
        "trigger_sc_scalar_answer_prob": primary_trigger_map["trigger_sc_scalar_answer_prob"],
        "random_trigger_sc": random_flags,
        "temp_steer": primary_trigger_map[PRIMARY_STRATEGY],
    }
    for strategy_name, flags in strategy_defs.items():
        preds, calls = _evaluate_strategy(
            sample_rows,
            flags,
            strategy_name=strategy_name,
            n_trigger=n_trigger,
            n_always=n_always,
        )
        strategy_preds[strategy_name] = preds
        cost_calls[strategy_name] = int(calls)

    accuracies = {
        name: _accuracy(preds, golds, verifiers=verifiers, dataset_names=dataset_names)
        for name, preds in strategy_preds.items()
    }
    n_eval = len(sample_rows)
    avg_calls = {name: float(total / max(1, n_eval)) for name, total in cost_calls.items()}

    accuracies["trigger_sc"] = accuracies[PRIMARY_STRATEGY]
    cost_calls["trigger_sc"] = cost_calls[PRIMARY_STRATEGY]
    avg_calls["trigger_sc"] = avg_calls[PRIMARY_STRATEGY]

    scalar_accuracy_keys = [name for name in accuracies if name.startswith("trigger_sc_scalar_")]
    scalar_best_key = max(scalar_accuracy_keys, key=lambda key: accuracies[key]) if scalar_accuracy_keys else None
    scalar_best_accuracy = accuracies[scalar_best_key] if scalar_best_key else None
    acc_base = accuracies["baseline_single"]
    acc_provenance = accuracies[PRIMARY_STRATEGY]
    acc_hidden = accuracies[HIDDEN_PROBE_STRATEGY]
    acc_always = accuracies["always_sc"]
    acc_temp = accuracies["temp_steer"]

    gain_per_extra_call_trigger = (acc_provenance - acc_base) / max(
        1e-8,
        avg_calls[PRIMARY_STRATEGY] - avg_calls["baseline_single"],
    )

    threshold_summary = {
        "provenance": _summarize_primary_thresholds({"provenance": provenance_thresholds[q_key_primary]}, sample_indices),
        "scalar_margin": _summarize_primary_thresholds(
            {"scalar_margin": scalar_thresholds.get("scalar_margin", {}).get(q_key_primary, np.zeros((len(basis.get('correct', [])),)))},
            sample_indices,
        ),
        "scalar_entropy": _summarize_primary_thresholds(
            {"scalar_entropy": scalar_thresholds.get("scalar_entropy", {}).get(q_key_primary, np.zeros((len(basis.get('correct', [])),)))},
            sample_indices,
        ),
        "scalar_answer_prob": _summarize_primary_thresholds(
            {"scalar_answer_prob": scalar_thresholds.get("scalar_answer_prob", {}).get(q_key_primary, np.zeros((len(basis.get('correct', [])),)))},
            sample_indices,
        ),
    }
    if hidden_probe_payload is not None:
        threshold_summary["hidden_probe"] = _summarize_primary_thresholds(
            {"hidden_probe": hidden_probe_thresholds[q_key_primary]},
            sample_indices,
        )

    trigger_rates = {
        "provenance": provenance_trigger_rate,
        "hidden_probe": float(np.mean(primary_trigger_map[HIDDEN_PROBE_STRATEGY])) if sample_rows else 0.0,
        "scalar_margin": float(np.mean(primary_trigger_map["trigger_sc_scalar_margin"])) if sample_rows else 0.0,
        "scalar_entropy": float(np.mean(primary_trigger_map["trigger_sc_scalar_entropy"])) if sample_rows else 0.0,
        "scalar_answer_prob": float(np.mean(primary_trigger_map["trigger_sc_scalar_answer_prob"])) if sample_rows else 0.0,
        "random": float(np.mean(random_flags)) if sample_rows else 0.0,
    }
    trigger_rates["trigger_sc"] = trigger_rates["provenance"]

    wrong = 1 - np.asarray(basis.get("correct", []), dtype=np.int64)
    risk_coverage = {
        "families": [
            build_risk_coverage_curve(
                np.asarray(provenance_payload.get("failure_score", []), dtype=np.float32),
                wrong,
                label="scalar_plus_provenance",
            ),
            build_risk_coverage_curve(
                np.asarray((hidden_probe_payload or {}).get("failure_score", []), dtype=np.float32),
                wrong,
                label="hidden_probe",
            ),
            build_risk_coverage_curve(
                np.asarray(scalar_failures.get("scalar_margin", []), dtype=np.float32),
                wrong,
                label="scalar_margin",
            ),
            build_risk_coverage_curve(
                np.asarray(scalar_failures.get("scalar_entropy", []), dtype=np.float32),
                wrong,
                label="scalar_entropy",
            ),
            build_risk_coverage_curve(
                np.asarray(scalar_failures.get("scalar_answer_prob", []), dtype=np.float32),
                wrong,
                label="scalar_answer_prob",
            ),
        ]
    }
    save_json(run_dir / "risk_coverage.json", risk_coverage)

    budget_rows: list[dict[str, Any]] = []
    strategy_frontier_rows: dict[str, dict[str, Any]] = {}
    for q in threshold_quantiles:
        q_key = f"{float(q):.2f}"
        strategy_flags = {
            PRIMARY_STRATEGY: [
                bool(provenance_failure[idx] >= provenance_thresholds[q_key][idx])
                for idx in sample_indices
            ],
            HIDDEN_PROBE_STRATEGY: [
                bool(hidden_probe_failure[idx] >= hidden_probe_thresholds[q_key][idx])
                if hidden_probe_failure is not None and q_key in hidden_probe_thresholds
                else False
                for idx in sample_indices
            ],
            "trigger_sc_scalar_margin": [
                bool(scalar_failures["scalar_margin"][idx] >= scalar_thresholds["scalar_margin"][q_key][idx])
                if "scalar_margin" in scalar_failures and q_key in scalar_thresholds.get("scalar_margin", {})
                else False
                for idx in sample_indices
            ],
            "trigger_sc_scalar_entropy": [
                bool(scalar_failures["scalar_entropy"][idx] >= scalar_thresholds["scalar_entropy"][q_key][idx])
                if "scalar_entropy" in scalar_failures and q_key in scalar_thresholds.get("scalar_entropy", {})
                else False
                for idx in sample_indices
            ],
            "trigger_sc_scalar_answer_prob": [
                bool(scalar_failures["scalar_answer_prob"][idx] >= scalar_thresholds["scalar_answer_prob"][q_key][idx])
                if "scalar_answer_prob" in scalar_failures and q_key in scalar_thresholds.get("scalar_answer_prob", {})
                else False
                for idx in sample_indices
            ],
        }
        for strategy_name, flags in strategy_flags.items():
            preds, calls = _evaluate_strategy(
                sample_rows,
                flags,
                strategy_name=strategy_name,
                n_trigger=n_trigger,
                n_always=n_always,
            )
            acc = _accuracy(preds, golds, verifiers=verifiers, dataset_names=dataset_names)
            row = {
                "strategy": strategy_name,
                "threshold_quantile": float(q),
                "accuracy": float(acc),
                "avg_calls_per_sample": float(calls / max(1, n_eval)),
                "trigger_rate": float(np.mean(flags)) if flags else 0.0,
                "gain_over_baseline": float(acc - acc_base),
            }
            budget_rows.append(row)
            strategy_frontier_rows[f"{strategy_name}@{q_key}"] = row

    for static_name in ("baseline_single", "sample_single", "always_sc", "random_trigger_sc", "temp_steer"):
        flags = strategy_defs[static_name]
        budget_rows.append(
            {
                "strategy": static_name,
                "threshold_quantile": primary_quantile,
                "accuracy": float(accuracies[static_name]),
                "avg_calls_per_sample": float(avg_calls[static_name]),
                "trigger_rate": float(np.mean(flags)) if flags else 0.0,
                "gain_over_baseline": float(accuracies[static_name] - acc_base),
            }
        )
        strategy_frontier_rows[static_name] = {
            "threshold_quantile": primary_quantile,
            "accuracy": float(accuracies[static_name]),
            "avg_calls_per_sample": float(avg_calls[static_name]),
            "trigger_rate": float(np.mean(flags)) if flags else 0.0,
            "gain_over_baseline": float(accuracies[static_name] - acc_base),
        }

    frontier_rows = evaluate_budget_rows(
        strategies=strategy_frontier_rows,
        primary_quantile=primary_quantile,
        output_csv=run_dir / "selective_frontier.csv",
    )
    provenance_budget_rows = [row for row in budget_rows if str(row.get("strategy")) == PRIMARY_STRATEGY]
    scalar_budget_rows = [row for row in budget_rows if str(row.get("strategy", "")).startswith("trigger_sc_scalar_")]
    frontier_summary = _frontier_gain_summary(
        provenance_budget_rows,
        scalar_budget_rows,
        primary_quantile=primary_quantile,
    )
    save_json(
        run_dir / "budget_sweep.json",
        {
            "primary_quantile": float(primary_quantile),
            "quantiles": [float(q) for q in threshold_quantiles],
            "rows": budget_rows,
            "frontier": frontier_rows,
            "frontier_summary": frontier_summary,
        },
    )

    for sample_index, row in zip(sample_indices, sample_rows):
        scalar_failure_scores = {
            "scalar_margin": (
                None if "scalar_margin" not in scalar_failures else float(scalar_failures["scalar_margin"][sample_index])
            ),
            "scalar_entropy": (
                None if "scalar_entropy" not in scalar_failures else float(scalar_failures["scalar_entropy"][sample_index])
            ),
            "scalar_answer_prob": (
                None
                if "scalar_answer_prob" not in scalar_failures
                else float(scalar_failures["scalar_answer_prob"][sample_index])
            ),
        }
        trace_rows.append(
            {
                "sample_id": int(row["sample_id"]),
                "gold_answer": row["gold_answer"],
                "baseline_pred": row["base_pred"],
                "baseline_correct": bool(
                    numeric_equal(
                        row["base_pred"],
                        row["gold_answer"],
                        verifier=row.get("verifier_name"),
                        dataset_name=row.get("dataset_name"),
                    )
                ),
                "sampled_preds": list(row["sampled_preds"]),
                "error_type": row.get("error_type"),
                "family_failure_scores": {
                    "provenance": float(provenance_failure[sample_index]),
                    "hidden_probe": None if hidden_probe_failure is None else float(hidden_probe_failure[sample_index]),
                    **scalar_failure_scores,
                },
                "thresholds_primary": {
                    "provenance": float(provenance_thresholds[q_key_primary][sample_index]),
                    "hidden_probe": (
                        None
                        if hidden_probe_failure is None or q_key_primary not in hidden_probe_thresholds
                        else float(hidden_probe_thresholds[q_key_primary][sample_index])
                    ),
                    "scalar_margin": (
                        None
                        if q_key_primary not in scalar_thresholds.get("scalar_margin", {})
                        else float(scalar_thresholds["scalar_margin"][q_key_primary][sample_index])
                    ),
                    "scalar_entropy": (
                        None
                        if q_key_primary not in scalar_thresholds.get("scalar_entropy", {})
                        else float(scalar_thresholds["scalar_entropy"][q_key_primary][sample_index])
                    ),
                    "scalar_answer_prob": (
                        None
                        if q_key_primary not in scalar_thresholds.get("scalar_answer_prob", {})
                        else float(scalar_thresholds["scalar_answer_prob"][q_key_primary][sample_index])
                    ),
                },
                "trigger_flags": {
                    PRIMARY_STRATEGY: bool(primary_trigger_map[PRIMARY_STRATEGY][len(trace_rows)]),
                    HIDDEN_PROBE_STRATEGY: bool(primary_trigger_map[HIDDEN_PROBE_STRATEGY][len(trace_rows)]),
                    "trigger_sc_scalar_margin": bool(primary_trigger_map["trigger_sc_scalar_margin"][len(trace_rows)]),
                    "trigger_sc_scalar_entropy": bool(primary_trigger_map["trigger_sc_scalar_entropy"][len(trace_rows)]),
                    "trigger_sc_scalar_answer_prob": bool(primary_trigger_map["trigger_sc_scalar_answer_prob"][len(trace_rows)]),
                    "random_trigger_sc": bool(random_flags[len(trace_rows)]),
                },
                "strategy_preds": {
                    strategy_name: strategy_preds[strategy_name][len(trace_rows)]
                    for strategy_name in strategy_preds
                    if strategy_name != "trigger_sc"
                },
            }
        )

    save_jsonl(run_dir / "decode_trace.jsonl", trace_rows)
    out = {
        "n_eval": int(n_eval),
        "routing_evaluation": "scalar_stratified_crossfit_4fold",
        "router_feature_families": ["scalar_only", "scalar_plus_provenance", "hidden_probe"],
        "threshold_quantile": float(primary_quantile),
        "budget_quantiles": [float(q) for q in threshold_quantiles],
        "failure_threshold": float(threshold_summary["provenance"]["provenance"]),
        "failure_thresholds": {
            "provenance": float(threshold_summary["provenance"]["provenance"]),
            "hidden_probe": (
                None if "hidden_probe" not in threshold_summary else float(threshold_summary["hidden_probe"]["hidden_probe"])
            ),
            "scalar_margin": float(threshold_summary["scalar_margin"]["scalar_margin"]),
            "scalar_entropy": float(threshold_summary["scalar_entropy"]["scalar_entropy"]),
            "scalar_answer_prob": float(threshold_summary["scalar_answer_prob"]["scalar_answer_prob"]),
        },
        "trigger_rate": float(trigger_rates["provenance"]),
        "trigger_rates": trigger_rates,
        "accuracy": accuracies,
        "cost_calls": cost_calls,
        "avg_calls_per_sample": avg_calls,
        "router_family_auc": {
            "scalar_plus_provenance": provenance_payload.get("summary", {}).get("crossfit_auc_wrong_answer"),
            "hidden_probe": (hidden_probe_payload or {}).get("summary", {}).get("crossfit_auc_wrong_answer"),
            "scalar_margin": safe_auc(wrong, scalar_failures.get("scalar_margin", np.asarray([], dtype=np.float32))),
            "scalar_entropy": safe_auc(wrong, scalar_failures.get("scalar_entropy", np.asarray([], dtype=np.float32))),
            "scalar_answer_prob": safe_auc(
                wrong,
                scalar_failures.get("scalar_answer_prob", np.asarray([], dtype=np.float32)),
            ),
        },
        "efficiency": {
            "trigger_sc_gain_over_baseline": float(acc_provenance - acc_base),
            "trigger_sc_provenance_gain_over_baseline": float(acc_provenance - acc_base),
            "trigger_sc_hidden_probe_gain_over_baseline": float(acc_hidden - acc_base),
            "always_sc_gain_over_baseline": float(acc_always - acc_base),
            "temp_steer_gain_over_baseline": float(acc_temp - acc_base),
            "trigger_sc_gain_over_best_scalar": (
                None if scalar_best_accuracy is None else float(acc_provenance - scalar_best_accuracy)
            ),
            "trigger_sc_provenance_gain_over_best_scalar": (
                None if scalar_best_accuracy is None else float(acc_provenance - scalar_best_accuracy)
            ),
            "trigger_sc_gain_over_best_scalar_matched_budget": frontier_summary["primary_matched_budget_gain"],
            "trigger_sc_provenance_gain_over_best_scalar_matched_budget": frontier_summary["primary_matched_budget_gain"],
            "trigger_sc_hidden_probe_gain_over_best_scalar": (
                None if scalar_best_accuracy is None else float(acc_hidden - scalar_best_accuracy)
            ),
            "temp_steer_gain_over_best_scalar": (
                None if scalar_best_accuracy is None else float(acc_temp - scalar_best_accuracy)
            ),
            "frontier_gain_over_best_scalar": frontier_summary["frontier_gain_over_best_scalar"],
            "frontier_area_gain_over_best_scalar": frontier_summary["frontier_area_gain_over_best_scalar"],
            "frontier_positive_budget_fraction_over_best_scalar": frontier_summary["frontier_positive_budget_fraction"],
            "frontier_best_row": frontier_summary["best_row"],
            "primary_matched_budget_best_scalar_accuracy": frontier_summary["primary_matched_budget_scalar_accuracy"],
            "gain_per_extra_call_trigger_sc": float(gain_per_extra_call_trigger),
            "best_scalar_trigger_name": scalar_best_key,
            "best_scalar_trigger_accuracy": scalar_best_accuracy,
        },
        "artifacts": {
            "router_models": str(run_dir / "router_models.pkl"),
            "router_models_summary": str(run_dir / "router_models_summary.json"),
            "budget_sweep": str(run_dir / "budget_sweep.json"),
            "risk_coverage": str(run_dir / "risk_coverage.json"),
            "selective_frontier": str(run_dir / "selective_frontier.csv"),
            "decode_trace": str(run_dir / "decode_trace.jsonl"),
        },
        "deprecated_aliases": {
            "trigger_sc": PRIMARY_STRATEGY,
        },
    }
    save_json(run_dir / "decode_ablation.json", out)
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--basis-path", default=None)
    ap.add_argument("--raw-path", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)
    run_dir = Path(args.run_dir)
    basis = load_pickle(Path(args.basis_path) if args.basis_path else run_dir / "basis.pkl")
    raw_payload = load_pickle(Path(args.raw_path) if args.raw_path else run_dir / "raw.pkl")
    run_decode_ablation(basis, cfg, run_dir, raw_payload=raw_payload)


if __name__ == "__main__":
    main()
