"""Lam sach va tong hop du lieu moi truong (nhiet do, do am) thanh dac trung theo thoi diem chup."""
from __future__ import annotations
import numpy as np
import pandas as pd


def clean_env(env: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """Loai trung lap, loai gia tri phi vat ly, resample + noi suy theo thoi gian (toi da 30 phut)."""
    e = env[["time", "temperature_c", "humidity_pct"]].dropna(subset=["time"]).drop_duplicates("time").set_index("time").sort_index()
    e.loc[~e["temperature_c"].between(-10, 60), "temperature_c"] = np.nan
    e.loc[~e["humidity_pct"].between(0, 100), "humidity_pct"] = np.nan
    r = e.resample(freq).mean()
    limit = max(1, int(pd.Timedelta("30min") / pd.Timedelta(freq)))
    r["env_gap"] = r["temperature_c"].isna()
    r[["temperature_c", "humidity_pct"]] = r[["temperature_c", "humidity_pct"]].interpolate("time", limit=limit)
    # ap suat hoi thieu hut (VPD, kPa): dong luc mat nuoc cua qua
    T, RH = r["temperature_c"], r["humidity_pct"]
    es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
    r["vpd_kpa"] = es * (1 - RH / 100)
    return r


R_GAS = 8.314462618e-3  # kJ mol-1 K-1


def mean_kinetic_temperature(temp_c: pd.Series, ea_kj_mol: float) -> pd.Series:
    """Nhiet do dong hoc trung binh (MKT) tich luy tu dau chuoi, do C.
    MKT = (Ea/R) / -ln( mean_i exp(-Ea/(R*T_i)) ), T tinh bang K.
    Tom tat lich su nhiet do bien doi thanh 1 nhiet do tuong duong theo Arrhenius
    (Kim et al. 2020, LWT 134:109968). Ea la tham so; can chon theo dong hoc chin cua qua."""
    tk = temp_c.astype(float) + 273.15
    w = np.exp(-ea_kj_mol / (R_GAS * tk))
    cm = w.expanding().mean()
    return (ea_kj_mol / R_GAS) / (-np.log(cm)) - 273.15


def env_features_at(times: pd.Series, env5: pd.DataFrame, start, rolling_hours=(1, 6, 24), base_temp=12.0,
                    mkt_ea_kj_mol: float | None = None) -> pd.DataFrame:
    step_h = (env5.index[1] - env5.index[0]) / pd.Timedelta("1h")
    e = env5.copy()
    for h in rolling_hours:
        w = f"{h}h"
        e[f"T_mean_{w}"] = e["temperature_c"].rolling(w).mean()
        e[f"RH_mean_{w}"] = e["humidity_pct"].rolling(w).mean()
        e[f"VPD_mean_{w}"] = e["vpd_kpa"].rolling(w).mean()
    e = e[e.index >= start]
    e["degree_hours"] = ((e["temperature_c"] - base_temp).clip(lower=0) * step_h).cumsum()
    e["vpd_hours"] = (e["vpd_kpa"] * step_h).cumsum()
    if mkt_ea_kj_mol:
        e["mkt_c"] = mean_kinetic_temperature(e["temperature_c"].ffill(), mkt_ea_kj_mol)
    idx = e.index.get_indexer(pd.DatetimeIndex(times), method="nearest")
    out = e.iloc[idx].reset_index(drop=True)
    out.columns = ["env_" + c if not c.startswith("env_") else c for c in out.columns]
    return out
