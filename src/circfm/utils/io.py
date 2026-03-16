import json
import math
import hashlib
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def _deep_merge(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in update.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _looks_like_path(key: str | None) -> bool:
    if key is None:
        return False
    return key.endswith(("_root", "_dir", "_path", "_file", "_csv", "_ckpt", "_checkpoint")) or key in {
        "config",
        "checkpoint",
        "out",
        "out_root",
        "out_prefix",
        "run_dir",
    }


def _normalize_values(obj: Any, base_dir: Path, *, key: str | None = None) -> Any:
    if isinstance(obj, dict):
        return {k: _normalize_values(v, base_dir, key=k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_values(v, base_dir, key=key) for v in obj]
    if isinstance(obj, str):
        value = os.path.expanduser(os.path.expandvars(obj))
        if _looks_like_path(key) and value and not Path(value).is_absolute():
            return str((base_dir / value).resolve())
        return value
    return obj


def _load_yaml(path: Path, seen: set[Path]) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    inherit = data.pop("inherit", None)
    if inherit is None:
        return _normalize_values(data, path.parent)

    parent = (path.parent / str(inherit)).resolve()
    if parent in seen:
        chain = " -> ".join(str(p) for p in [*seen, parent])
        raise ValueError(f"cyclic config inheritance: {chain}")
    if not parent.exists():
        raise FileNotFoundError(f"inherit config not found: {parent}")

    base = _load_yaml(parent, seen | {parent})
    merged = _deep_merge(base, data)
    return _normalize_values(merged, path.parent)


def load_yaml(path: str | Path) -> Dict[str, Any]:
    p = Path(path).resolve()
    return _load_yaml(p, {p})


def _sanitize_json(x: Any) -> Any:
    if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
        return str(x)
    if isinstance(x, dict):
        return {k: _sanitize_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitize_json(v) for v in x]
    return x


def dump_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _sanitize_json(data)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, allow_nan=False)


def config_hash(cfg: Dict[str, Any], n: int = 10) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:n]
