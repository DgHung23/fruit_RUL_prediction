"""Doc mot phien thu (session) do phan mem chup tao ra.

Cau truc phien (vi du 20261208_181219_MANGO_01):
  session.json, manifest.csv, timestamp.csv, env.csv, events.log
  rgb/<ngay>/<index>_<ngay>_<gio>.jpg
  thermal/<ngay>/<stem>_temp.npy (float32 do C), _raw.npy (uint16), _color.png
  env/<ngay>/<stem>.json
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

TZ = "Asia/Ho_Chi_Minh"


@dataclass
class Session:
    root: Path
    meta: dict
    manifest: pd.DataFrame
    env: pd.DataFrame

    @property
    def session_id(self) -> str:
        return self.root.name

    def frames(self, only_available: bool = True) -> pd.DataFrame:
        """Bang cac lan chup; only_available=True chi giu frame co file RGB tren dia."""
        m = self.manifest
        if only_available:
            m = m[m["rgb_path"].map(lambda p: Path(p).exists())]
        return m.reset_index(drop=True)

    def thermal_path(self, row) -> Path | None:
        p = row.get("thermal_temp_path")
        return Path(p) if isinstance(p, str) and Path(p).exists() else None


def load_session(root: str | Path) -> Session:
    root = Path(root)
    meta = json.loads((root / "session.json").read_text(encoding="utf-8")) if (root / "session.json").exists() else {}
    man = pd.read_csv(root / "manifest.csv")
    man["time"] = pd.to_datetime(man["timestamp"], format="ISO8601").dt.tz_convert(TZ)
    man["rgb_path"] = man["rgb_file"].map(lambda r: str(root / r) if isinstance(r, str) else None)
    man["thermal_temp_path"] = man["thermal_temp_file"].map(lambda r: str(root / r) if isinstance(r, str) else None)
    env = pd.read_csv(root / "env.csv") if (root / "env.csv").exists() else pd.DataFrame()
    if len(env):
        env["time"] = pd.to_datetime(env["timestamp"], format="ISO8601").dt.tz_convert(TZ)
    return Session(root, meta, man, env)


def read_thermal(path: str | Path) -> np.ndarray:
    """Doc ma tran nhiet do (do C). Khong cho phep pickle vi file la du lieu ngoai."""
    a = np.load(path, allow_pickle=False)
    return a.astype(np.float32)
