from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from provenance_gsm8k.src.collect.reuse import collect_fingerprint
from provenance_gsm8k.src.utils.io import save_json, save_jsonl
from provenance_gsm8k.src.utils.metrics import parse_final_answer


DECODE_SAMPLE_CACHE_SCHEMA_VERSION = 1
DECODE_SAMPLE_CACHE_RECORD = "decode_sample_cache.json"
DECODE_SAMPLE_CACHE_ARTIFACT = "decode_samples.jsonl"


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _sanitize_model_cfg(model_cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(model_cfg)
    out.pop("hf_token", None)
    return out


def _sampling_decode_cfg(decode_cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "trigger_temperature": float(decode_cfg.get("trigger_temperature", 0.7)),
        "max_new_tokens": int(decode_cfg.get("max_new_tokens", 256)),
        "top_p": float(decode_cfg.get("top_p", 1.0)),
        "top_k": int(decode_cfg.get("top_k", 50)),
    }


def decode_sample_signature(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": DECODE_SAMPLE_CACHE_SCHEMA_VERSION,
        "seed": int(cfg.get("seed", 42)),
        "collect_fingerprint": collect_fingerprint(cfg),
        "model": _sanitize_model_cfg(dict(cfg.get("model", {}) or {})),
        "prompt": copy.deepcopy(dict(cfg.get("prompt", {}) or {})),
        "decode_sampling": _sampling_decode_cfg(dict(cfg.get("decode", {}) or {})),
    }


def decode_sample_fingerprint(cfg: dict[str, Any]) -> str:
    payload = json.dumps(decode_sample_signature(cfg), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def decode_sample_cache_enabled(cfg: dict[str, Any]) -> bool:
    disable_env = str(os.environ.get("PROVENANCE_DISABLE_DECODE_SAMPLE_REUSE", "")).strip().lower()
    if disable_env in {"1", "true", "yes", "on"}:
        return False
    decode_cfg = dict(cfg.get("decode", {}) or {})
    return bool(decode_cfg.get("reuse_sample_cache", True))


def decode_sample_cache_search_root(cfg: dict[str, Any], run_dir: Path) -> Path:
    decode_cfg = dict(cfg.get("decode", {}) or {})
    explicit = str(decode_cfg.get("reuse_sample_search_root") or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()

    collect_cfg = dict(cfg.get("collect", {}) or {})
    collect_root = str(collect_cfg.get("reuse_search_root") or "").strip()
    if collect_root:
        path = Path(collect_root).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()

    outputs_root = str(dict(cfg.get("paths", {}) or {}).get("outputs_root") or "").strip()
    if outputs_root:
        path = Path(outputs_root).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()
    return run_dir.parent


def required_decode_extra_samples(cfg: dict[str, Any]) -> int:
    decode_cfg = dict(cfg.get("decode", {}) or {})
    n_trigger = max(2, int(decode_cfg.get("trigger_samples", 3)))
    n_always = max(2, int(decode_cfg.get("always_sc_samples", 3)))
    return max(max(0, n_always - 1), max(0, n_trigger - 1))


def decode_eval_limit(cfg: dict[str, Any]) -> int:
    return int(dict(cfg.get("decode", {}) or {}).get("eval_limit", 500))


def _limited_records(raw_payload: dict[str, Any], eval_limit: int) -> list[dict[str, Any]]:
    records = list(raw_payload.get("records", []))
    return records[:eval_limit] if eval_limit > 0 else records


def _base_row_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    verifier_name = rec.get("verifier_name")
    dataset_name = rec.get("dataset_name")
    return {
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
        "sampled_texts": [],
        "sampled_preds": [],
        "scalars": dict(rec.get("scalars", {})),
        "error_type": rec.get("error_type"),
    }


def base_decode_sample_rows(raw_payload: dict[str, Any], *, eval_limit: int) -> list[dict[str, Any]]:
    return [_base_row_from_record(rec) for rec in _limited_records(raw_payload, eval_limit)]


def _cache_rows_from_decode_samples(run_dir: Path) -> list[dict[str, Any]]:
    return _load_jsonl(run_dir / DECODE_SAMPLE_CACHE_ARTIFACT)


def _cache_rows_from_legacy_trace(run_dir: Path, raw_payload: dict[str, Any]) -> list[dict[str, Any]]:
    trace_rows = _load_jsonl(run_dir / "decode_trace.jsonl")
    if not trace_rows:
        return []
    raw_by_id = {int(rec["sample_id"]): rec for rec in raw_payload.get("records", [])}
    out = []
    for trace in trace_rows:
        sample_id = int(trace["sample_id"])
        rec = raw_by_id.get(sample_id)
        if rec is None:
            continue
        base = _base_row_from_record(rec)
        base["gold_answer"] = trace.get("gold_answer", base["gold_answer"])
        base["base_pred"] = str(trace.get("baseline_pred", base["base_pred"]))
        base["sampled_preds"] = list(trace.get("sampled_preds", []) or [])
        base["sampled_texts"] = []
        base["error_type"] = trace.get("error_type", base.get("error_type"))
        out.append(base)
    return out


def _read_candidate_rows(run_dir: Path, raw_payload: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
    rows = _cache_rows_from_decode_samples(run_dir)
    if rows:
        return rows, DECODE_SAMPLE_CACHE_ARTIFACT
    rows = _cache_rows_from_legacy_trace(run_dir, raw_payload)
    if rows:
        return rows, "decode_trace.jsonl"
    return [], ""


def validate_decode_sample_rows(
    rows: list[dict[str, Any]],
    raw_payload: dict[str, Any],
    *,
    eval_limit: int,
    required_extra_count: int,
) -> list[dict[str, Any]] | None:
    expected = _limited_records(raw_payload, eval_limit)
    if len(rows) < len(expected):
        return None

    out = []
    for cached, rec in zip(rows, expected):
        if int(cached.get("sample_id", -1)) != int(rec["sample_id"]):
            return None
        sampled_texts = list(cached.get("sampled_texts", []) or [])
        sampled_preds = list(cached.get("sampled_preds", []) or [])
        if len(sampled_preds) < required_extra_count and len(sampled_texts) >= required_extra_count:
            verifier_name = rec.get("verifier_name")
            dataset_name = rec.get("dataset_name")
            sampled_preds = [
                parse_final_answer(str(text), verifier=verifier_name, dataset_name=dataset_name)
                for text in sampled_texts
            ]
        if len(sampled_preds) < required_extra_count:
            return None
        base = _base_row_from_record(rec)
        base["sampled_texts"] = sampled_texts[:required_extra_count]
        base["sampled_preds"] = [str(pred) for pred in sampled_preds[:required_extra_count]]
        out.append(base)
    return out


def decode_sample_cache_record_payload(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    source_run_dir: Path | None,
    reuse_mode: str,
    n_rows: int,
    sample_count_per_record: int,
    source_artifact: str,
) -> dict[str, Any]:
    return {
        "schema_version": DECODE_SAMPLE_CACHE_SCHEMA_VERSION,
        "fingerprint": decode_sample_fingerprint(cfg),
        "signature": decode_sample_signature(cfg),
        "run_dir": str(run_dir),
        "source_run_dir": str(source_run_dir or run_dir),
        "source_artifact": source_artifact,
        "reuse_mode": reuse_mode,
        "n_rows": int(n_rows),
        "sample_count_per_record": int(sample_count_per_record),
    }


def write_decode_sample_cache_record(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    source_run_dir: Path | None,
    reuse_mode: str,
    rows: list[dict[str, Any]],
    source_artifact: str,
) -> dict[str, Any]:
    sample_count = min((len(row.get("sampled_preds", []) or []) for row in rows), default=0)
    payload = decode_sample_cache_record_payload(
        cfg,
        run_dir=run_dir,
        source_run_dir=source_run_dir,
        reuse_mode=reuse_mode,
        n_rows=len(rows),
        sample_count_per_record=sample_count,
        source_artifact=source_artifact,
    )
    save_json(run_dir / DECODE_SAMPLE_CACHE_RECORD, payload)
    return payload


def write_decode_sample_cache(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    rows: list[dict[str, Any]],
    source_run_dir: Path | None,
    reuse_mode: str,
    source_artifact: str = DECODE_SAMPLE_CACHE_ARTIFACT,
) -> None:
    save_jsonl(run_dir / DECODE_SAMPLE_CACHE_ARTIFACT, rows)
    write_decode_sample_cache_record(
        cfg,
        run_dir=run_dir,
        source_run_dir=source_run_dir,
        reuse_mode=reuse_mode,
        rows=rows,
        source_artifact=source_artifact,
    )


def _fallback_record_from_snapshot(run_dir: Path, raw_payload: dict[str, Any]) -> dict[str, Any] | None:
    snapshot = _load_json(run_dir / "config.snapshot.json")
    if not snapshot:
        return None
    rows, source_artifact = _read_candidate_rows(run_dir, raw_payload)
    if not rows:
        return None
    sample_count = min((len(row.get("sampled_preds", []) or []) for row in rows), default=0)
    return decode_sample_cache_record_payload(
        snapshot,
        run_dir=run_dir,
        source_run_dir=run_dir,
        reuse_mode="legacy_decode_trace" if source_artifact == "decode_trace.jsonl" else "legacy_decode_samples",
        n_rows=len(rows),
        sample_count_per_record=sample_count,
        source_artifact=source_artifact,
    )


def load_decode_sample_cache_record(run_dir: Path, raw_payload: dict[str, Any]) -> dict[str, Any] | None:
    rows, _ = _read_candidate_rows(run_dir, raw_payload)
    if not rows:
        return None
    payload = _load_json(run_dir / DECODE_SAMPLE_CACHE_RECORD)
    if payload and payload.get("fingerprint"):
        return payload
    return _fallback_record_from_snapshot(run_dir, raw_payload)


def load_decode_sample_cache_rows(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    raw_payload: dict[str, Any],
    required_extra_count: int,
    eval_limit: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], str] | None:
    record = load_decode_sample_cache_record(run_dir, raw_payload)
    if not record or str(record.get("fingerprint")) != decode_sample_fingerprint(cfg):
        return None
    rows, source_artifact = _read_candidate_rows(run_dir, raw_payload)
    valid = validate_decode_sample_rows(
        rows,
        raw_payload,
        eval_limit=eval_limit,
        required_extra_count=required_extra_count,
    )
    if valid is None:
        return None
    return valid, record, source_artifact


def find_decode_sample_cache_candidate(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    raw_payload: dict[str, Any],
    required_extra_count: int,
    eval_limit: int,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any], str] | None:
    search_root = decode_sample_cache_search_root(cfg, run_dir)
    if not search_root.exists():
        return None
    candidates = sorted(
        [path for path in search_root.iterdir() if path.is_dir() and path != run_dir],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        loaded = load_decode_sample_cache_rows(
            cfg,
            run_dir=candidate,
            raw_payload=raw_payload,
            required_extra_count=required_extra_count,
            eval_limit=eval_limit,
        )
        if loaded is None:
            continue
        rows, record, source_artifact = loaded
        return candidate, rows, record, source_artifact
    return None
