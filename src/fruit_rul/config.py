"""Doc cau hinh theo 3 tang: base -> fruit -> session (tang sau ghi de tang truoc)."""
from __future__ import annotations
import copy
from pathlib import Path
import yaml


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {} if p.exists() else {}


def load_config(root: str | Path, session_id: str | None = None, fruit: str | None = None) -> dict:
    root = Path(root)
    cfg = _load(root / "configs" / "base.yaml")
    sess = _load(root / "configs" / "sessions" / f"{session_id}.yaml") if session_id else {}
    fruit = fruit or sess.get("fruit")
    if fruit:
        cfg = deep_merge(cfg, _load(root / "configs" / "fruits" / f"{fruit}.yaml"))
    cfg = deep_merge(cfg, sess)
    cfg["_root"] = str(root)
    return cfg
