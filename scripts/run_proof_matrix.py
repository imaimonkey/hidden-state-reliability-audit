#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def dump_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, sort_keys=False, allow_unicode=True)


def slug(text: str) -> str:
    out = str(text).strip().lower()
    for old, new in (("/", "_"), ("-", "_"), (".", "_"), (":", "_")):
        out = out.replace(old, new)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def parse_csv_list(text: str) -> list[str]:
    if not text:
        return []
    return [item.strip() for item in text.split(",") if item.strip()]


def _dataset_aliases(dataset: dict[str, Any]) -> set[str]:
    name = str(dataset.get("name", "")).strip()
    aliases = {name.lower()}
    if name:
        aliases.add(slug(name))
        aliases.add(slug(name.split("/")[-1]))
    config = str(dataset.get("config", "")).strip()
    split = str(dataset.get("split", "")).strip()
    if name and split:
        aliases.add(f"{name.lower()}|{str(config).lower()}|{split.lower()}")
    return {alias for alias in aliases if alias}


def _dataset_matches(dataset: dict[str, Any], selected: list[str]) -> bool:
    if not selected:
        return True
    aliases = _dataset_aliases(dataset)
    wanted = {item.strip().lower() for item in selected if item.strip()}
    return not aliases.isdisjoint(wanted)


def _normalize_selector_list(value: Any) -> list[str]:
    if value in (None, ""):
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    raise TypeError(f"Unsupported selector value: {value!r}")


def _resolve_regime_spec(name: str, spec: Any) -> dict[str, Any]:
    if isinstance(spec, str):
        return {"name": name, "config_path": spec, "datasets": []}
    if isinstance(spec, dict):
        config_path = spec.get("config") or spec.get("path")
        if not config_path:
            raise ValueError(f"Regime '{name}' must define 'config'.")
        return {
            "name": name,
            "config_path": str(config_path),
            "datasets": _normalize_selector_list(spec.get("datasets")),
        }
    raise TypeError(f"Unsupported regime spec for '{name}': {spec!r}")


def build_run_name(
    regime: str,
    seed: int,
    model_path: str,
    dataset: dict[str, Any],
    *,
    run_name_suffix: str = "",
) -> str:
    model_slug = slug(model_path.split("/")[-1])
    dataset_slug = slug(str(dataset.get("name", "dataset")).split("/")[-1])
    regime_slug = "fs" if regime == "fewshot" else "zs" if regime == "zeroshot" else slug(regime)
    base = f"proof_{regime_slug}_s{seed}_{model_slug}_{dataset_slug}"
    suffix_slug = slug(run_name_suffix)
    if suffix_slug:
        return f"{base}_{suffix_slug}"
    return base


def materialize_config(
    base_cfg: dict[str, Any],
    run_name: str,
    seed: int,
    model_path: str,
    dataset: dict[str, Any],
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["seed"] = int(seed)
    cfg.setdefault("paths", {})
    cfg["paths"]["run_name"] = run_name
    cfg.setdefault("model", {})
    cfg["model"]["model_path"] = model_path
    cfg.setdefault("dataset", {})
    for key in ("name", "config", "split", "limit", "question_field", "answer_field"):
        if key in dataset:
            cfg["dataset"][key] = dataset[key]
    return cfg


def python_bin(root: Path) -> str:
    candidate = root / ".venv" / "bin" / "python"
    if candidate.exists():
        return str(candidate)
    return sys.executable


def _free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists():
        if probe.parent == probe:
            break
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _resolve_hf_cache_root(root: Path, env: dict[str, str]) -> tuple[Path, str]:
    explicit = str(env.get("HF_CACHE_DIR") or env.get("HF_HOME") or "").strip()
    if explicit:
        return (Path(explicit).expanduser(), "explicit")
    hub_cache = str(env.get("HF_HUB_CACHE") or "").strip()
    if hub_cache:
        return (Path(hub_cache).expanduser().parent, "explicit_hub")
    transformers_cache = str(env.get("TRANSFORMERS_CACHE") or "").strip()
    if transformers_cache:
        return (Path(transformers_cache).expanduser().parent, "explicit_transformers")

    min_free_gb = float(env.get("HF_CACHE_MIN_FREE_GB", "25"))
    min_free_bytes = int(min_free_gb * (1024**3))
    candidates: list[tuple[Path, str]] = []

    home_cache = Path(env.get("HOME", str(Path.home()))).expanduser() / ".cache" / "huggingface"
    candidates.append((home_cache, "home"))

    slurm_tmpdir = str(env.get("SLURM_TMPDIR") or "").strip()
    if slurm_tmpdir:
        candidates.append((Path(slurm_tmpdir).expanduser() / "huggingface", "slurm_tmpdir"))

    user_name = str(env.get("USER") or "").strip()
    if user_name:
        scratch_cache = Path("/scratch") / user_name / "huggingface"
        candidates.append((scratch_cache, "scratch"))

    candidates.append((root / ".cache" / "huggingface", "repo"))

    best_path = candidates[0][0]
    best_source = candidates[0][1]
    best_free = -1
    for path, source in candidates:
        free_bytes = _free_bytes(path)
        if free_bytes > best_free:
            best_path = path
            best_source = source
            best_free = free_bytes
        if free_bytes >= min_free_bytes:
            return (path, source)
    return (best_path, best_source)


def _build_runtime_env(root: Path, base_env: dict[str, str]) -> tuple[dict[str, str], Path, str]:
    env = dict(base_env)
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    cache_root, cache_source = _resolve_hf_cache_root(root, env)
    if not any(str(env.get(key) or "").strip() for key in ("HF_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_CACHE")):
        env["HF_CACHE_DIR"] = str(cache_root)
        env["HF_HOME"] = str(cache_root)
        env["HF_HUB_CACHE"] = str(cache_root / "hub")
    Path(env.get("HF_HOME", str(cache_root))).mkdir(parents=True, exist_ok=True)
    Path(env.get("HF_HUB_CACHE", str(cache_root / "hub"))).mkdir(parents=True, exist_ok=True)
    if str(env.get("TRANSFORMERS_CACHE") or "").strip():
        Path(str(env["TRANSFORMERS_CACHE"])).mkdir(parents=True, exist_ok=True)
    return (env, cache_root, cache_source)


def _run_has_required_artifacts(run_dir: Path, required_artifacts: list[str]) -> bool:
    if not required_artifacts:
        return (run_dir / "analysis.json").exists()
    return all((run_dir / name).exists() for name in required_artifacts)


def parse_args() -> argparse.Namespace:
    root = repo_root()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--protocol",
        default=str(root / "provenance_gsm8k" / "configs" / "proof_protocol.yaml"),
    )
    ap.add_argument("--executor", choices=["print", "local", "sbatch"], default="print")
    ap.add_argument("--regimes", default="")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--datasets", default="")
    ap.add_argument("--model-paths", default="")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--config-out-dir",
        default=str(root / "results" / "proof" / "configs"),
    )
    ap.add_argument(
        "--manifest-path",
        default=str(root / "results" / "proof" / "matrix_manifest.json"),
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    root = repo_root()
    protocol_path = Path(args.protocol)
    protocol = load_yaml(protocol_path)

    matrix = protocol.get("matrix", {})
    required_artifacts = list(protocol.get("requirements", {}).get("completeness", {}).get("required_artifacts", []))
    regimes = matrix.get("regimes", {})
    regime_specs = {
        regime_name: _resolve_regime_spec(regime_name, regime_spec)
        for regime_name, regime_spec in regimes.items()
    }
    selected_regimes = parse_csv_list(args.regimes) or list(regime_specs.keys())
    seeds = [int(x) for x in (parse_csv_list(args.seeds) or [str(v) for v in matrix.get("seeds", [])])]
    models = parse_csv_list(args.model_paths) or list(matrix.get("models", []))
    all_datasets = list(matrix.get("datasets", []))
    selected_datasets = parse_csv_list(args.datasets)
    datasets = [dataset for dataset in all_datasets if _dataset_matches(dataset, selected_datasets)]
    if selected_datasets and not datasets:
        raise ValueError(f"No datasets matched --datasets={args.datasets!r}")

    config_out_dir = Path(args.config_out_dir)
    runs_root = root / "provenance_gsm8k" / "outputs" / "runs"
    pybin = python_bin(root)
    runtime_env, cache_root, cache_source = _build_runtime_env(root, os.environ.copy())
    manifest_rows = []

    print(f"[proof-matrix] hf_cache_root={cache_root}")
    print(f"[proof-matrix] hf_cache_source={cache_source}")
    print(f"[proof-matrix] hf_hub_disable_xet={runtime_env.get('HF_HUB_DISABLE_XET')}")

    for regime in selected_regimes:
        regime_spec = regime_specs.get(regime)
        if not regime_spec:
            raise ValueError(f"Unknown regime '{regime}'")
        base_cfg_rel = str(regime_spec["config_path"])
        base_cfg_path = (root / base_cfg_rel).resolve()
        base_cfg = load_yaml(base_cfg_path)
        run_name_suffix = str(base_cfg.get("paths", {}).get("run_name_suffix", "")).strip()
        regime_datasets = [dataset for dataset in datasets if _dataset_matches(dataset, regime_spec["datasets"])]
        if regime_spec["datasets"] and not regime_datasets:
            wanted = ",".join(regime_spec["datasets"])
            raise ValueError(f"Regime '{regime}' did not match any datasets from selectors: {wanted}")

        for seed in seeds:
            for model_path in models:
                for dataset in regime_datasets:
                    run_name = build_run_name(
                        regime,
                        seed,
                        model_path,
                        dataset,
                        run_name_suffix=run_name_suffix,
                    )
                    run_dir = runs_root / run_name
                    config_path = config_out_dir / f"{run_name}.yaml"
                    cfg = materialize_config(base_cfg, run_name, seed, model_path, dataset)
                    dump_yaml(config_path, cfg)

                    exists = _run_has_required_artifacts(run_dir, required_artifacts)
                    manifest_rows.append(
                        {
                            "run_name": run_name,
                            "regime": regime,
                            "seed": seed,
                            "model_path": model_path,
                            "dataset": dataset,
                            "config_path": str(config_path),
                            "run_dir": str(run_dir),
                            "artifacts_complete": exists,
                        }
                    )
                    if args.skip_existing and exists:
                        continue

                    if args.executor == "print":
                        print(
                            f"CONFIG_PATH={config_path} RUN_DIR={run_dir} "
                            f"sbatch {root / 'scripts' / 'run_experiments.sh'}"
                        )
                        continue

                    if args.executor == "local":
                        subprocess.run(
                            [
                                pybin,
                                "-m",
                                "provenance_gsm8k.src.run_pipeline",
                                "--config",
                                str(config_path),
                                "--run-dir",
                                str(run_dir),
                            ],
                            cwd=root,
                            check=True,
                            env=runtime_env,
                        )
                        continue

                    env = runtime_env.copy()
                    env["CONFIG_PATH"] = str(config_path)
                    env["RUN_DIR"] = str(run_dir)
                    subprocess.run(
                        ["sbatch", str(root / "scripts" / "run_experiments.sh")],
                        cwd=root,
                        check=True,
                        env=env,
                    )

    manifest_path = Path(args.manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[proof-matrix] manifest={manifest_path}")
    print(f"[proof-matrix] planned_runs={len(manifest_rows)}")


if __name__ == "__main__":
    main()
