import datetime as _dt
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict

import yaml


def ensure_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def now_tag() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(path: str | Path, payload: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_pickle(path: str | Path, payload: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def load_pickle(path: str | Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def init_run_dir(cfg: Dict[str, Any]) -> Path:
    outputs_root = Path(cfg["paths"]["outputs_root"])
    run_name = cfg["paths"].get("run_name", "auto")
    if run_name == "auto" or not run_name:
        run_name = now_tag()
    run_dir = outputs_root / run_name
    ensure_dir(run_dir)
    ensure_dir(run_dir / "plots")
    return run_dir


def resolve_token(cli_token: str | None, env: dict[str, str] | None = None) -> str | None:
    env = env or os.environ
    token = cli_token or env.get("HF_TOKEN") or env.get("HUGGINGFACE_HUB_TOKEN") or env.get("HUGGING_FACE_HUB_TOKEN")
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
