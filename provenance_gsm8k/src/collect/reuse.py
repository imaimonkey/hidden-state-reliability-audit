from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from provenance_gsm8k.src.utils.io import save_json


COLLECT_CACHE_SCHEMA_VERSION = 1
COLLECT_CACHE_RECORD = "collect_cache.json"
REQUIRED_COLLECT_ARTIFACTS = ("raw.pkl", "collect_summary.json")
OPTIONAL_COLLECT_ARTIFACTS = ("raw_light.jsonl",)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _sanitize_model_cfg(model_cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(model_cfg)
    out.pop("hf_token", None)
    return out


def _sanitize_collect_cfg(collect_cfg: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(collect_cfg)
    out.pop("enabled", None)
    out.pop("reuse_cache", None)
    out.pop("reuse_search_root", None)
    out.pop("reuse_link_mode", None)
    return out


def collect_signature(cfg: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": COLLECT_CACHE_SCHEMA_VERSION,
        "seed": int(cfg.get("seed", 42)),
        "model": _sanitize_model_cfg(dict(cfg.get("model", {}) or {})),
        "prompt": copy.deepcopy(dict(cfg.get("prompt", {}) or {})),
        "dataset": copy.deepcopy(dict(cfg.get("dataset", {}) or {})),
        "collect": _sanitize_collect_cfg(dict(cfg.get("collect", {}) or {})),
    }


def collect_fingerprint(cfg: dict[str, Any]) -> str:
    payload = json.dumps(collect_signature(cfg), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def collect_cache_enabled(cfg: dict[str, Any]) -> bool:
    disable_env = str(os.environ.get("PROVENANCE_DISABLE_COLLECT_REUSE", "")).strip().lower()
    if disable_env in {"1", "true", "yes", "on"}:
        return False
    collect_cfg = dict(cfg.get("collect", {}) or {})
    return bool(collect_cfg.get("reuse_cache", True))


def collect_cache_search_root(cfg: dict[str, Any], run_dir: Path) -> Path:
    collect_cfg = dict(cfg.get("collect", {}) or {})
    explicit = str(collect_cfg.get("reuse_search_root") or "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()
    outputs_root = str(dict(cfg.get("paths", {}) or {}).get("outputs_root") or "").strip()
    if outputs_root:
        path = Path(outputs_root).expanduser()
        return path if path.is_absolute() else (Path.cwd() / path).resolve()
    return run_dir.parent


def collect_cache_link_mode(cfg: dict[str, Any]) -> str:
    collect_cfg = dict(cfg.get("collect", {}) or {})
    mode = str(collect_cfg.get("reuse_link_mode", "symlink")).strip().lower()
    return mode if mode in {"symlink", "copy"} else "symlink"


def collect_cache_record_payload(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    source_run_dir: Path | None,
    reuse_mode: str,
) -> dict[str, Any]:
    return {
        "schema_version": COLLECT_CACHE_SCHEMA_VERSION,
        "fingerprint": collect_fingerprint(cfg),
        "signature": collect_signature(cfg),
        "run_dir": str(run_dir),
        "source_run_dir": str(source_run_dir or run_dir),
        "reuse_mode": reuse_mode,
    }


def write_collect_cache_record(
    cfg: dict[str, Any],
    *,
    run_dir: Path,
    source_run_dir: Path | None,
    reuse_mode: str,
) -> dict[str, Any]:
    payload = collect_cache_record_payload(
        cfg,
        run_dir=run_dir,
        source_run_dir=source_run_dir,
        reuse_mode=reuse_mode,
    )
    save_json(run_dir / COLLECT_CACHE_RECORD, payload)
    return payload


def _has_collect_artifacts(run_dir: Path) -> bool:
    return all((run_dir / name).exists() for name in REQUIRED_COLLECT_ARTIFACTS)


def _fallback_record_from_snapshot(run_dir: Path) -> dict[str, Any] | None:
    snapshot = _load_json(run_dir / "config.snapshot.json")
    if not snapshot:
        return None
    return {
        "schema_version": COLLECT_CACHE_SCHEMA_VERSION,
        "fingerprint": collect_fingerprint(snapshot),
        "signature": collect_signature(snapshot),
        "run_dir": str(run_dir),
        "source_run_dir": str(run_dir),
        "reuse_mode": "legacy_snapshot",
    }


def load_collect_cache_record(run_dir: Path) -> dict[str, Any] | None:
    if not _has_collect_artifacts(run_dir):
        return None
    payload = _load_json(run_dir / COLLECT_CACHE_RECORD)
    if payload and payload.get("fingerprint"):
        return payload
    return _fallback_record_from_snapshot(run_dir)


def local_collect_cache_hit(cfg: dict[str, Any], run_dir: Path) -> dict[str, Any] | None:
    record = load_collect_cache_record(run_dir)
    if not record:
        return None
    if str(record.get("fingerprint")) != collect_fingerprint(cfg):
        return None
    return record


def find_collect_cache_candidate(cfg: dict[str, Any], run_dir: Path) -> Path | None:
    search_root = collect_cache_search_root(cfg, run_dir)
    if not search_root.exists():
        return None
    fingerprint = collect_fingerprint(cfg)
    candidates = sorted(
        [path for path in search_root.iterdir() if path.is_dir() and path != run_dir],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        record = load_collect_cache_record(candidate)
        if not record:
            continue
        if str(record.get("fingerprint")) == fingerprint:
            return candidate
    return None


def _replace_with_link_or_copy(source: Path, target: Path, mode: str) -> str:
    if target.exists() or target.is_symlink():
        target.unlink()
    if mode == "copy":
        shutil.copy2(source, target)
        return "copy"
    try:
        rel = os.path.relpath(source, start=target.parent)
        target.symlink_to(rel)
        return "symlink"
    except OSError:
        shutil.copy2(source, target)
        return "copy"


def materialize_collect_cache(source_run_dir: Path, target_run_dir: Path, *, mode: str) -> str:
    target_run_dir.mkdir(parents=True, exist_ok=True)
    realized_mode = mode
    for name in (*REQUIRED_COLLECT_ARTIFACTS, *OPTIONAL_COLLECT_ARTIFACTS):
        source = source_run_dir / name
        if not source.exists():
            continue
        realized_mode = _replace_with_link_or_copy(source, target_run_dir / name, realized_mode)
    return realized_mode
