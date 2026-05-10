#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from packaging.specifiers import SpecifierSet
from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    tomllib = None


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


ROOT = repo_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _run(cmd: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, check=False)


def _disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            break
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _estimated_model_cache_gb(model_path: str) -> float:
    overrides = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct": 20.0,
        "Qwen/Qwen2.5-7B-Instruct": 18.0,
    }
    return float(overrides.get(str(model_path), 20.0))


def _resolve_runtime_hf_cache(root: Path, env: dict[str, str]) -> dict[str, Any]:
    explicit = str(env.get("HF_CACHE_DIR") or env.get("HF_HOME") or "").strip()
    if explicit:
        cache_root = Path(explicit).expanduser()
        return {
            "cache_root": cache_root,
            "hub_cache": Path(env.get("HF_HUB_CACHE", cache_root / "hub")).expanduser(),
            "transformers_cache": Path(env.get("TRANSFORMERS_CACHE", cache_root / "transformers")).expanduser(),
            "source": "explicit",
            "xet_disabled": str(env.get("HF_HUB_DISABLE_XET", "1")).strip().lower() not in {"0", "false", "no"},
        }

    hub_cache = str(env.get("HF_HUB_CACHE") or "").strip()
    if hub_cache:
        cache_root = Path(hub_cache).expanduser().parent
        return {
            "cache_root": cache_root,
            "hub_cache": Path(hub_cache).expanduser(),
            "transformers_cache": Path(env.get("TRANSFORMERS_CACHE", cache_root / "transformers")).expanduser(),
            "source": "explicit_hub",
            "xet_disabled": str(env.get("HF_HUB_DISABLE_XET", "1")).strip().lower() not in {"0", "false", "no"},
        }

    transformers_cache = str(env.get("TRANSFORMERS_CACHE") or "").strip()
    if transformers_cache:
        cache_root = Path(transformers_cache).expanduser().parent
        return {
            "cache_root": cache_root,
            "hub_cache": Path(env.get("HF_HUB_CACHE", cache_root / "hub")).expanduser(),
            "transformers_cache": Path(transformers_cache).expanduser(),
            "source": "explicit_transformers",
            "xet_disabled": str(env.get("HF_HUB_DISABLE_XET", "1")).strip().lower() not in {"0", "false", "no"},
        }

    min_free_gb = float(env.get("HF_CACHE_MIN_FREE_GB", "25"))
    min_free_bytes = int(min_free_gb * (1024**3))
    home = Path(env.get("HOME", str(Path.home()))).expanduser()
    candidates: list[tuple[Path, str]] = [(home / ".cache" / "huggingface", "home")]

    slurm_tmpdir = str(env.get("SLURM_TMPDIR") or "").strip()
    if slurm_tmpdir:
        candidates.append((Path(slurm_tmpdir).expanduser() / "huggingface", "slurm_tmpdir"))

    user_name = str(env.get("USER") or "").strip()
    if user_name:
        candidates.append((Path("/scratch") / user_name / "huggingface", "scratch"))

    candidates.append((root / ".cache" / "huggingface", "repo"))

    best = {
        "cache_root": candidates[0][0],
        "hub_cache": candidates[0][0] / "hub",
        "transformers_cache": candidates[0][0] / "transformers",
        "source": candidates[0][1],
        "free_bytes": -1,
    }
    for candidate_root, source in candidates:
        free_bytes = _disk_free_bytes(candidate_root)
        if free_bytes > int(best["free_bytes"]):
            best = {
                "cache_root": candidate_root,
                "hub_cache": candidate_root / "hub",
                "transformers_cache": candidate_root / "transformers",
                "source": source,
                "free_bytes": free_bytes,
            }
        if free_bytes >= min_free_bytes:
            best = {
                "cache_root": candidate_root,
                "hub_cache": candidate_root / "hub",
                "transformers_cache": candidate_root / "transformers",
                "source": source,
                "free_bytes": free_bytes,
            }
            break

    best["xet_disabled"] = True
    return best


def _model_cache_repo_dir(hub_cache: Path, model_path: str) -> Path:
    return hub_cache / f"models--{str(model_path).replace('/', '--')}"


def _model_likely_cached(hub_cache: Path, model_path: str) -> bool:
    repo_dir = _model_cache_repo_dir(hub_cache, model_path)
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.exists():
        return False
    for snapshot_dir in snapshots_dir.iterdir():
        if not snapshot_dir.is_dir():
            continue
        has_index = any(snapshot_dir.glob("*.index.json"))
        has_weights = any(snapshot_dir.glob("*.safetensors")) or any(snapshot_dir.glob("pytorch_model*.bin"))
        if has_index and has_weights:
            return True
    return False


def _find_python(root: Path) -> str:
    venv = root / ".venv" / "bin" / "python"
    if venv.exists():
        return str(venv)
    return sys.executable


def _load_project_python_spec(root: Path) -> str | None:
    path = root / "pyproject.toml"
    if tomllib is not None:
        with path.open("rb") as fh:
            pyproject = tomllib.load(fh)
        project = pyproject.get("project", {}) if isinstance(pyproject, dict) else {}
        value = project.get("requires-python")
        return str(value).strip() if value else None

    text = path.read_text(encoding="utf-8")
    project_match = re.search(r"(?sm)^\[project\]\n(.*?)(?:^\[|\Z)", text)
    if not project_match:
        return None
    body = project_match.group(1)
    requires_match = re.search(r'(?m)^\s*requires-python\s*=\s*"([^"]+)"\s*$', body)
    if not requires_match:
        return None
    return requires_match.group(1).strip()


def _python_version_details(python_bin: str) -> dict[str, Any]:
    proc = _run(
        [
            python_bin,
            "-c",
            (
                "import json, sys; "
                "print(json.dumps({'executable': sys.executable, 'version': sys.version.split()[0]}))"
            ),
        ],
        ROOT,
    )
    if proc.returncode != 0:
        return {"returncode": proc.returncode, "stderr_tail": proc.stderr[-300:]}
    try:
        return json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"stdout": proc.stdout[-300:], "stderr_tail": proc.stderr[-300:]}


def _dependency_import_check(python_bin: str) -> dict[str, Any]:
    script = """
import json
mods = ['torch', 'transformers', 'yaml', 'datasets', 'sklearn', 'matplotlib', 'tqdm']
results = {}
for name in mods:
    try:
        __import__(name)
        results[name] = 'ok'
    except Exception as exc:
        results[name] = f"{type(exc).__name__}: {str(exc)[:120]}"
print(json.dumps(results))
""".strip()
    proc = _run(
        [
            python_bin,
            "-c",
            script,
        ],
        ROOT,
    )
    if proc.returncode != 0:
        return {"pass": False, "details": {"returncode": proc.returncode, "stderr_tail": proc.stderr[-300:]}}
    try:
        payload = json.loads(proc.stdout.strip())
    except json.JSONDecodeError:
        return {"pass": False, "details": {"stdout": proc.stdout[-300:], "stderr_tail": proc.stderr[-300:]}}
    failures = {name: status for name, status in payload.items() if status != "ok"}
    return {"pass": not failures, "details": {"modules": payload, "failures": failures}}


def _resolve_hf_token() -> str | None:
    token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    )
    if token:
        return token
    token_file = Path.home() / ".secrets" / "hf_token"
    if token_file.exists():
        token = token_file.read_text(encoding="utf-8").strip()
        if token:
            return token
    try:
        from huggingface_hub import HfFolder
    except Exception:
        return None
    try:
        return HfFolder.get_token()
    except Exception:
        return None


def _check_model_access(model_path: str, token: str | None) -> tuple[bool, dict[str, Any]]:
    local_path = Path(model_path).expanduser()
    if local_path.exists():
        config_path = local_path / "config.json" if local_path.is_dir() else local_path
        return config_path.exists(), {"model_path": model_path, "mode": "local", "config_path": str(config_path)}

    try:
        from huggingface_hub import hf_hub_download

        resolved = hf_hub_download(repo_id=model_path, filename="config.json", token=token)
        return True, {
            "model_path": model_path,
            "mode": "hub",
            "token_present": bool(token),
            "config_path": resolved,
        }
    except Exception as exc:
        return False, {
            "model_path": model_path,
            "mode": "hub",
            "token_present": bool(token),
            "error": f"{type(exc).__name__}: {str(exc)[:240]}",
        }


def _legacy_model_paths(legacy_targets: list[str], runs_root: Path) -> dict[str, str]:
    paths: dict[str, str] = {}
    for name in legacy_targets:
        snapshot = _load_json(runs_root / name / "config.snapshot.json") or {}
        model_cfg = snapshot.get("model", {}) if isinstance(snapshot, dict) else {}
        model_path = model_cfg.get("model_path")
        if model_path:
            paths[name] = str(model_path)
    return paths


def _legacy_decode_targets(runs_root: Path) -> list[str]:
    targets: list[str] = []
    for run_dir in sorted(runs_root.iterdir()):
        if not run_dir.is_dir():
            continue
        decode = _load_json(run_dir / "decode_ablation.json")
        if not decode:
            continue
        accuracy = decode.get("accuracy", {})
        efficiency = decode.get("efficiency", {})
        has_scalar_baselines = any(str(key).startswith("trigger_sc_scalar_") for key in accuracy.keys())
        has_frontier_metrics = (
            efficiency.get("trigger_sc_gain_over_best_scalar_matched_budget") is not None
            and efficiency.get("frontier_gain_over_best_scalar") is not None
        )
        budget_sweep = _load_json(run_dir / "budget_sweep.json") or {}
        has_decode_sidecars = all(
            (run_dir / name).exists()
            for name in ("decode_trace.jsonl", "router_models_summary.json", "risk_coverage.json", "selective_frontier.csv")
        )
        if has_scalar_baselines and has_frontier_metrics and budget_sweep.get("frontier_summary") is not None and has_decode_sidecars:
            continue
        if (run_dir / "basis.pkl").exists() and (run_dir / "config.snapshot.json").exists():
            targets.append(run_dir.name)
    return targets


def _matrix_plan_count(manifest_path: Path) -> int:
    if not manifest_path.exists():
        return 0
    payload = _load_json(manifest_path)
    if not isinstance(payload, list):
        return 0
    return len(payload)


def _protocol_uses_full_benchmark(protocol: dict[str, Any], root: Path) -> bool:
    matrix = protocol.get("matrix", {}) if isinstance(protocol, dict) else {}
    datasets = list(matrix.get("datasets", []))
    if any(int(dataset.get("limit", 0) or 0) == 0 for dataset in datasets):
        return True
    regimes = matrix.get("regimes", {}) or {}
    for rel_path in regimes.values():
        cfg_path = (root / rel_path).resolve()
        if not cfg_path.exists():
            continue
        cfg = _load_yaml(cfg_path)
        decode_cfg = cfg.get("decode", {}) if isinstance(cfg, dict) else {}
        if int(decode_cfg.get("eval_limit", 0) or 0) == 0:
            return True
    return False


def _is_gated(detail: dict[str, Any]) -> bool:
    gated = detail.get("gated")
    if gated is None:
        return False
    if isinstance(gated, bool):
        return gated
    text = str(gated).strip().lower()
    return text not in {"", "false", "none", "0"}


def _dataset_question_field_complete(dataset_cfg: dict[str, Any]) -> bool:
    question_field = str(dataset_cfg.get("question_field", "")).strip()
    dataset_name = str(dataset_cfg.get("name", "")).strip().lower()
    if not question_field:
        return False
    if "chilled/svamp" in dataset_name:
        fields = {part.strip().lower() for part in re.split(r"[+,|]", question_field) if part.strip()}
        return "question_concat" in fields or {"body", "question"}.issubset(fields)
    return True


def build_status(
    output_dir: Path,
    protocol_path: Path,
    model_overrides: list[str] | None = None,
    refresh_required: bool = False,
) -> dict[str, Any]:
    python_bin = _find_python(ROOT)
    runs_root = ROOT / "provenance_gsm8k" / "outputs" / "runs"
    python_spec = _load_project_python_spec(ROOT)
    version_details = _python_version_details(python_bin)

    protocol = _load_yaml(protocol_path)
    matrix = protocol.get("matrix", {})
    outputs_cfg = protocol.get("outputs", {}) if isinstance(protocol, dict) else {}
    manifest_rel = str(outputs_cfg.get("manifest_path", "results/proof/matrix_manifest.json"))
    manifest_path = (ROOT / manifest_rel).resolve()
    report_output_dir = (ROOT / str(outputs_cfg.get("report_output_dir", "results/proof_current"))).resolve()
    config_out_dir = (ROOT / str(outputs_cfg.get("config_out_dir", "results/proof/configs"))).resolve()
    setup_output_dir = (ROOT / str(outputs_cfg.get("setup_output_dir", output_dir))).resolve()
    results_root = (ROOT / "results").resolve()
    for path in (results_root, output_dir, report_output_dir, config_out_dir, setup_output_dir, manifest_path.parent):
        path.mkdir(parents=True, exist_ok=True)
    requirements = protocol.get("requirements", {})
    protocol_models = list(matrix.get("models", []))
    models = list(model_overrides or protocol_models)
    datasets = list(matrix.get("datasets", []))
    regime_map = matrix.get("regimes", {}) or {}
    regimes = list(regime_map.keys())
    seeds = list(matrix.get("seeds", []))
    hf_runtime = _resolve_runtime_hf_cache(ROOT, os.environ.copy())
    hub_cache_dir = Path(hf_runtime["hub_cache"])
    uncached_models = [
        str(model_path) for model_path in models if not _model_likely_cached(hub_cache_dir, str(model_path))
    ]
    estimated_download_gb = sum(_estimated_model_cache_gb(model_path) for model_path in uncached_models)
    cache_free_gb = float(_disk_free_bytes(Path(hf_runtime["cache_root"]))) / float(1024**3)
    min_seeds_required = max(1, int(requirements.get("robustness", {}).get("min_seeds_per_regime", 1)))
    regime_configs: dict[str, dict[str, Any]] = {}
    for regime_name, rel_path in regime_map.items():
        cfg_path = (ROOT / rel_path).resolve()
        regime_configs[regime_name] = _load_yaml(cfg_path) if cfg_path.exists() else {}

    predictive_stability = {}
    for regime_name, regime_cfg in regime_configs.items():
        pred_cfg = regime_cfg.get("predictive", {}) if isinstance(regime_cfg, dict) else {}
        predictive_stability[regime_name] = {
            "repeated_splits": int(pred_cfg.get("repeated_splits", 1)),
            "threshold_strategy": str(pred_cfg.get("threshold_strategy", "fixed_0.5")),
        }
    predictive_stability_pass = len(seeds) >= 2 or all(
        int(item.get("repeated_splits", 1)) >= 8
        and str(item.get("threshold_strategy", "fixed_0.5")).strip().lower() not in {"fixed", "fixed_0.5", "default"}
        for item in predictive_stability.values()
    )

    helper_scripts = {
        "proof_matrix": ROOT / "scripts" / "run_proof_matrix.py",
        "proof_report": ROOT / "provenance_gsm8k" / "src" / "analysis" / "proof_report.py",
        "refresh_decode": ROOT / "scripts" / "refresh_decode_ablation.py",
        "doctor": ROOT / "scripts" / "validate_proof_setup.py",
        "orchestrator": ROOT / "scripts" / "proof_ready.py",
    }

    checks: list[dict[str, Any]] = []

    for name, path in helper_scripts.items():
        checks.append(
            {
                "name": f"script_exists:{name}",
                "pass": path.exists(),
                "details": {"path": str(path)},
            }
        )

    checks.extend(
        [
            {
                "name": "python_entrypoint",
                "pass": bool(python_bin),
                "details": {"python": python_bin},
            },
            {
                "name": "python_version_supported",
                "pass": (
                    "version" in version_details
                    and (
                        python_spec is None
                        or Version(str(version_details["version"])) in SpecifierSet(str(python_spec))
                    )
                ),
                "details": {
                    "python": python_bin,
                    "version": version_details.get("version"),
                    "requires_python": python_spec,
                    "error": version_details.get("stderr_tail"),
                },
            },
            {
                "name": "slurm_submit_available",
                "pass": shutil.which("sbatch") is not None,
                "details": {"sbatch": shutil.which("sbatch")},
            },
            {
                "name": "proof_protocol_has_regimes",
                "pass": len(regimes) >= 1,
                "details": {"regimes": regimes},
            },
            {
                "name": "proof_protocol_has_seeds",
                "pass": len(seeds) >= min_seeds_required,
                "details": {"seeds": seeds, "min_seeds_per_regime": min_seeds_required},
            },
            {
                "name": "proof_protocol_predictive_stability",
                "pass": predictive_stability_pass,
                "details": {
                    "seeds": seeds,
                    "requirement": (
                        "If running fewer than 2 seeds, enable repeated predictive splits with a train-tuned threshold."
                    ),
                    "predictive": predictive_stability,
                },
            },
            {
                "name": "proof_protocol_has_required_artifacts",
                "pass": len(requirements.get("completeness", {}).get("required_artifacts", [])) >= 4,
                "details": {"required_artifacts": requirements.get("completeness", {}).get("required_artifacts", [])},
            },
            {
                "name": "proof_protocol_has_models",
                "pass": len(models) >= 1,
                "details": {"models": models, "protocol_models": protocol_models},
            },
            {
                "name": "proof_protocol_has_datasets",
                "pass": len(datasets) >= 1 and all("<" not in str(ds.get("name", "")) for ds in datasets),
                "details": {"datasets": datasets},
            },
            {
                "name": "proof_protocol_cross_benchmark_capable",
                "pass": all("question_field" in ds and "answer_field" in ds for ds in datasets),
                "details": {"datasets": datasets},
            },
            {
                "name": "proof_protocol_question_fields_complete",
                "pass": all(_dataset_question_field_complete(ds) for ds in datasets),
                "details": {
                    "datasets": datasets,
                    "svamp_requirement": "Use question_concat or combine Body+Question for ChilleD/SVAMP.",
                },
            },
            {
                "name": "results_dirs_exist",
                "pass": all(path.exists() for path in (results_root, report_output_dir, config_out_dir, setup_output_dir, manifest_path.parent)),
                "details": {
                    "results_root": str(results_root),
                    "setup_output_dir": str(setup_output_dir),
                    "report_output_dir": str(report_output_dir),
                    "config_out_dir": str(config_out_dir),
                    "manifest_dir": str(manifest_path.parent),
                },
            },
            {
                "name": "runtime_hf_cache_configured",
                "pass": True,
                "details": {
                    "cache_root": str(hf_runtime["cache_root"]),
                    "hub_cache": str(hf_runtime["hub_cache"]),
                    "transformers_cache": str(hf_runtime["transformers_cache"]),
                    "source": hf_runtime["source"],
                    "hf_hub_disable_xet": hf_runtime["xet_disabled"],
                },
            },
            {
                "name": "runtime_hf_cache_space",
                "pass": (not uncached_models) or cache_free_gb >= estimated_download_gb,
                "details": {
                    "cache_root": str(hf_runtime["cache_root"]),
                    "free_gb": round(cache_free_gb, 2),
                    "uncached_models": uncached_models,
                    "estimated_download_gb": round(estimated_download_gb, 2),
                    "note": (
                        "Checks the selected runtime cache target, not just ~/.cache/huggingface. "
                        "If this fails, set HF_CACHE_DIR to a larger filesystem before running."
                    ),
                },
            },
        ]
    )

    dep_check = _dependency_import_check(python_bin)
    checks.append(
        {
            "name": "python_dependencies_importable",
            "pass": dep_check["pass"],
            "details": dep_check["details"],
        }
    )

    help_checks = [
        [python_bin, "scripts/run_proof_matrix.py", "--help"],
        [python_bin, "scripts/refresh_decode_ablation.py", "--help"],
        [python_bin, "scripts/proof_ready.py", "--help"],
    ]
    for cmd in help_checks:
        proc = _run(cmd, ROOT)
        checks.append(
            {
                "name": f"cli_help:{Path(cmd[1]).name}",
                "pass": proc.returncode == 0,
                "details": {"returncode": proc.returncode, "stderr_tail": proc.stderr[-300:]},
            }
        )

    legacy_targets = _legacy_decode_targets(runs_root)
    token = _resolve_hf_token()
    model_access = {}
    inaccessible_models: list[str] = []
    for model_path in models:
        passed, details = _check_model_access(str(model_path), token)
        model_access[str(model_path)] = details
        if not passed:
            inaccessible_models.append(str(model_path))
    checks.append(
        {
            "name": "protocol_models_accessible",
            "pass": not inaccessible_models,
            "details": {
                "token_present": bool(token),
                "inaccessible_models": inaccessible_models,
                "models": model_access,
            },
        }
    )

    legacy_model_paths = _legacy_model_paths(legacy_targets, runs_root)
    legacy_access = {}
    blocked_targets: list[str] = []
    for run_name, model_path in legacy_model_paths.items():
        passed, details = _check_model_access(model_path, token)
        legacy_access[run_name] = details
        if not passed:
            blocked_targets.append(run_name)
    checks.append(
        {
            "name": "legacy_refresh_targets_accessible",
            "pass": (not refresh_required) or (not blocked_targets),
            "details": {
                "refresh_required": bool(refresh_required),
                "token_present": bool(token),
                "blocked_targets": blocked_targets,
                "targets": legacy_access,
            },
        }
    )

    gated_protocol_models = sorted(
        model_path
        for model_path, details in model_access.items()
        if isinstance(details, dict) and _is_gated(details)
    )
    gated_legacy_targets = sorted(
        run_name
        for run_name, details in legacy_access.items()
        if isinstance(details, dict) and _is_gated(details)
    )

    plan_count = _matrix_plan_count(manifest_path)
    report_output_dir_rel = str(outputs_cfg.get("report_output_dir", "results/proof_current"))
    proof_status = _load_json((ROOT / report_output_dir_rel).resolve() / "proof_claim_checklist.json") or {}
    full_benchmark_mode = _protocol_uses_full_benchmark(protocol, ROOT)
    value_of_compute_mode = "value_of_compute" in str(protocol_path).lower()
    audit_mode = "reliability_audit" in str(protocol_path).lower()
    quoted_protocol = shlex.quote(str(protocol_path))
    quoted_output_dir = shlex.quote(str(output_dir))
    quoted_report_output_dir = shlex.quote(report_output_dir_rel)
    quoted_audit_transfer_protocol = shlex.quote(
        "provenance_gsm8k/configs/proof_protocol_reliability_audit_transfer.yaml"
    )

    ready_for_execution = all(item["pass"] for item in checks)

    status = {
        "ready_for_execution": ready_for_execution,
        "python": python_bin,
        "checks": checks,
        "matrix_summary": {
            "regimes": regimes,
            "seeds": seeds,
            "models": models,
            "protocol_models": protocol_models,
            "datasets": datasets,
            "planned_runs": plan_count,
        },
        "legacy_decode_refresh_targets": legacy_targets,
        "legacy_refresh_blocked_targets": blocked_targets,
        "current_proof_status": proof_status.get("overall_status"),
        "remediation": {
            "model_access": (
                "Provide HF_TOKEN, store it in ~/.secrets/hf_token, or run huggingface-cli login for gated models."
                if inaccessible_models or blocked_targets
                else "none"
            ),
            "gated_refresh_note": (
                "HF token is not required for matrix submission, but it is required to refresh legacy decode artifacts "
                "for gated models."
                if (not token and gated_legacy_targets)
                else "none"
            ),
            "open_model_override": (
                "Use --model-paths Qwen/Qwen2.5-7B-Instruct for new proof matrix runs if you want an ungated model."
            ),
            "rerun_policy": (
                "Final full-benchmark profiles should rerun without --skip-existing so older partial runs do not get silently reused."
                if full_benchmark_mode
                else "Standard matrix profiles may use --skip-existing if matching runs already exist."
            ),
            "hf_cache": (
                f"Runtime cache root resolves to {hf_runtime['cache_root']}. "
                "Set HF_CACHE_DIR to a larger filesystem if the selected cache target is too small."
            ),
        },
        "next_commands": {
            "doctor": (
                f"{python_bin} scripts/proof_ready.py doctor "
                f"--output-dir {quoted_output_dir} --protocol {quoted_protocol}"
            ),
            "refresh_decode": (
                f"{python_bin} scripts/proof_ready.py refresh-decode --run-dirs {','.join(legacy_targets)}"
                if legacy_targets
                else f"{python_bin} scripts/proof_ready.py refresh-decode"
            ),
            "plan": (
                f"{python_bin} scripts/proof_ready.py plan --protocol {quoted_protocol}"
                if full_benchmark_mode
                else f"{python_bin} scripts/proof_ready.py plan --protocol {quoted_protocol} --skip-existing"
            ),
            "run": (
                f"{python_bin} scripts/proof_ready.py run --protocol {quoted_protocol}"
                if full_benchmark_mode
                else f"{python_bin} scripts/proof_ready.py run --protocol {quoted_protocol} --skip-existing"
            ),
            "submit": (
                f"{python_bin} scripts/proof_ready.py submit --protocol {quoted_protocol}"
                if full_benchmark_mode
                else f"{python_bin} scripts/proof_ready.py submit --protocol {quoted_protocol} --skip-existing"
            ),
            "report": (
                (
                    f"{python_bin} scripts/proof_ready.py value-of-compute-report "
                    f"--output-dir {quoted_report_output_dir} --protocol {quoted_protocol}"
                )
                if value_of_compute_mode
                else (
                    f"{python_bin} scripts/proof_ready.py audit-report "
                    f"--output-dir results/reliability_audit/report "
                    f"--core-protocol {quoted_protocol} "
                    f"--transfer-protocol {quoted_audit_transfer_protocol}"
                )
                if audit_mode
                else (
                    f"{python_bin} scripts/proof_ready.py report "
                    f"--output-dir {quoted_report_output_dir} --protocol {quoted_protocol}"
                )
            ),
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "proof_setup_status.json").write_text(
        json.dumps(status, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Proof Setup Status",
        "",
        f"- ready_for_execution: `{status['ready_for_execution']}`",
        f"- current_proof_status: `{status['current_proof_status']}`",
        f"- planned_runs: `{status['matrix_summary']['planned_runs']}`",
        "",
        "## Checks",
        "",
    ]
    for item in checks:
        lines.append(
            f"- {'PASS' if item['pass'] else 'FAIL'} `{item['name']}`: {json.dumps(item['details'], ensure_ascii=False)}"
        )
    lines.extend(["", "## Legacy Decode Refresh Targets", ""])
    if legacy_targets:
        for name in legacy_targets:
            lines.append(f"- {name}")
    else:
        lines.append("- none")
    lines.extend(["", "## Remediation", ""])
    for key, value in status["remediation"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Next Commands", ""])
    for key, value in status["next_commands"].items():
        lines.append(f"- `{key}`: `{value}`")

    (output_dir / "proof_setup_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return status


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "proof_setup"),
    )
    ap.add_argument(
        "--protocol",
        default=str(ROOT / "provenance_gsm8k" / "configs" / "proof_protocol.yaml"),
    )
    ap.add_argument(
        "--model-paths",
        default="",
        help="Comma-separated model overrides to validate instead of protocol matrix models.",
    )
    ap.add_argument(
        "--refresh-required",
        action="store_true",
        help="Treat inaccessible legacy refresh targets as a readiness failure.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model_overrides = [item.strip() for item in str(args.model_paths).split(",") if item.strip()]
    status = build_status(
        output_dir=Path(args.output_dir),
        protocol_path=Path(args.protocol),
        model_overrides=model_overrides or None,
        refresh_required=bool(args.refresh_required),
    )
    print(f"[proof-setup] ready_for_execution={status['ready_for_execution']}")
    print(f"[proof-setup] report={Path(args.output_dir) / 'proof_setup_status.md'}")


if __name__ == "__main__":
    main()
