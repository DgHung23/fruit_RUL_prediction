"""Nhan EOL thay the cho phan tich do nhay (KHONG thay data/labels/eol.csv).

firmness_eol(): EOL = luc do cung Shore C trung binh cua qua cat nguong (noi suy tuyen tinh giua 2 lan do);
qua chua cat nguong o lan do cuoi -> bi kiem duyet tai lan do cuoi.
relabel(): tinh lai eol_time / event_observed / rul / rul_lower_bound trong dataset.csv tu mot bang nhan.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def firmness_eol(meas: pd.DataFrame, thr: float, col: str = "firm_mean") -> pd.DataFrame:
    m = meas.copy()
    m["t"] = pd.to_datetime(m["time"], format="ISO8601", utc=True)
    rows = []
    for (s, f), g in m.sort_values("t").groupby(["session_id", "fruit_id"]):
        v = g[col].to_numpy(float); t = g["t"].to_numpy()
        eol = None
        for k in range(1, len(v)):
            if v[k] <= thr < v[k - 1]:
                a = (v[k - 1] - thr) / (v[k - 1] - v[k])
                eol = pd.Timestamp(t[k - 1]) + a * (pd.Timestamp(t[k]) - pd.Timestamp(t[k - 1]))
                win = (pd.Timestamp(t[k - 1]), pd.Timestamp(t[k]))
                break
        if eol is None and v[0] <= thr:
            eol, win = pd.Timestamp(t[0]), (pd.Timestamp(t[0]), pd.Timestamp(t[0]))
        rows.append(dict(session_id=s, fruit_id=f, eol_time=eol,
                         window_start=win[0] if eol is not None else pd.NaT,
                         window_end=win[1] if eol is not None else pd.NaT,
                         censor_time=pd.NaT if eol is not None else pd.Timestamp(t[-1]),
                         criterion=f"{col}<={thr:g} (interp)"))
    return pd.DataFrame(rows)


def relabel(ds: pd.DataFrame, eol: pd.DataFrame, shift_h: dict | None = None) -> pd.DataFrame:
    d = ds.copy()
    t = pd.to_datetime(d["time"], format="ISO8601", utc=True)
    e = eol.copy()
    for c in ("eol_time", "censor_time"):
        e[c] = pd.to_datetime(e[c], format="ISO8601", utc=True)
    if shift_h:
        for f, h in shift_h.items():
            e.loc[e.fruit_id == f, "eol_time"] += pd.Timedelta(hours=h)
    mp = d[["session_id", "fruit_id"]].merge(e[["session_id", "fruit_id", "eol_time", "censor_time"]], how="left")
    ev = mp["eol_time"].notna().to_numpy()
    tt = pd.Series(t.to_numpy(), index=mp.index)
    rul = ((mp["eol_time"] - tt) / pd.Timedelta("1h")).to_numpy()
    lb = ((mp["censor_time"] - tt) / pd.Timedelta("1h")).to_numpy()
    d["event_observed"] = ev
    d["rul"] = np.where(ev, rul, np.nan)
    d["rul_lower_bound"] = np.where(ev, rul, lb)
    d["eol_time"] = mp["eol_time"].values
    return d
