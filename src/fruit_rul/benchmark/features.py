"""Bang dac trung cho benchmark RUL (causal: moi dac trung tai t chi dung du lieu <= t).

Buoc:
1. Loc frame: bo qc_exclude_suggest == 1, bo frame sau EOL (qua co su kien) hoac sau lan kiem tra cuoi (qua bi kiem duyet).
2. Lam muot nhan qua: trung vi truot 1 gio chi nhin qua khu, theo tung qua.
3. Them dac trung tuong doi: gia tri - trung binh 6 gio dau cua chinh qua do (moc rieng moi qua,
   bu khac biet mau ban dau giua cac qua), va xu huong 24 gio: x(t) - x(t-24h).
4. Gom theo phuong thuc (modality): rgb, thermal, env, firm, time.
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

RGB_BASE = ["L_mean", "L_std", "a_mean", "b_mean", "a_p10", "a_p90", "chroma_mean", "hue_lab_mean",
            "hue_lab_p10", "hue_lab_p90", "yellow_frac", "spot_frac", "spot_density_per_10kpx", "a_over_b",
            "exg", "rg_ratio", "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_entropy",
            "area_px", "solidity", "eccentricity"]
THERMAL_BASE = ["th_t_mean", "th_t_p10", "th_t_p90", "th_t_std", "th_dt_bg", "th_dt_env"]
ENV_BASE = ["env_temperature_c", "env_humidity_pct", "env_vpd_kpa", "env_T_mean_6h", "env_RH_mean_6h",
            "env_VPD_mean_6h", "env_T_mean_24h", "env_RH_mean_24h", "env_VPD_mean_24h", "env_degree_hours",
            "env_vpd_hours", "env_mkt_c"]
FIRM_BASE = ["firm_mean_last", "firm_side_front_last", "firm_min_last"]
# dac trung lay "tuong doi so voi luc dau" va "xu huong 24h"
REL_RGB = ["L_mean", "a_mean", "b_mean", "chroma_mean", "hue_lab_mean", "hue_lab_p10", "yellow_frac",
           "spot_frac", "spot_density_per_10kpx", "a_over_b", "glcm_entropy", "glcm_contrast", "area_px"]
REL_THERMAL = ["th_dt_bg", "th_dt_env", "th_t_std"]
REL_FIRM = ["firm_mean_last", "firm_min_last"]

SMOOTH_FRAMES = 12      # 1 gio voi nhip 5 phut
BASELINE_H = 6.0
TREND_H = 24.0


def _per_fruit(df, fn):
    return df.groupby("fruit_uid", group_keys=False, sort=False).apply(fn)


def prepare(dataset: pd.DataFrame, exclude_qc: bool = True) -> tuple[pd.DataFrame, dict]:
    d = dataset.copy()
    alt = os.environ.get("RUL_ALT_LABELS")      # phan tich do nhay nhan: duong dan bang nhan thay the
    if alt:
        from .altlabels import relabel
        d = relabel(d, pd.read_csv(alt))
    d["time"] = pd.to_datetime(d["time"], format="ISO8601", utc=True)
    d = d.sort_values(["fruit_uid", "time"]).reset_index(drop=True)
    # bu gia tri thieu (anh nhiet hong vai frame) bang gia tri gan nhat truoc do, cung qua
    base_cols = [c for c in RGB_BASE + THERMAL_BASE + ENV_BASE + FIRM_BASE if c in d.columns]
    d[base_cols] = d.groupby("fruit_uid")[base_cols].ffill()
    # lam muot causal (truoc khi loc QC, de cua so lien tuc theo thoi gian)
    smooth_cols = [c for c in RGB_BASE + THERMAL_BASE if c in d.columns]
    if exclude_qc and "qc_exclude_suggest" in d:
        # frame bi tac dong khong vao cua so lam muot
        d.loc[d["qc_exclude_suggest"] == 1, smooth_cols] = np.nan
    d[smooth_cols] = d.groupby("fruit_uid")[smooth_cols].transform(
        lambda s: s.rolling(SMOOTH_FRAMES, min_periods=3).median())
    t0 = d.groupby("fruit_uid")["time"].transform("min")
    d["t_h"] = (d["time"] - t0) / pd.Timedelta("1h")
    feats = {"rgb": [], "thermal": [], "env": [], "firm": [], "time": ["t_h"]}
    # tuong doi so voi 6 gio dau cua chinh qua
    for mod, cols in (("rgb", REL_RGB), ("thermal", REL_THERMAL), ("firm", REL_FIRM)):
        for c in cols:
            if c not in d:
                continue
            if mod == "firm":
                base = d.groupby("fruit_uid")[c].transform(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
            else:
                base = d[c].where(d["t_h"] <= BASELINE_H).groupby(d["fruit_uid"]).transform("mean")
            d[f"{c}__rel"] = d[c] - base
            feats[mod].append(f"{c}__rel")
    # xu huong 24 gio (chi rgb/thermal): x(t) - x(t - 24h), tra bang merge_asof theo tung qua
    trend_cols = [c for c in REL_RGB + REL_THERMAL if c in d]
    parts = []
    for uid, g in d.groupby("fruit_uid", sort=False):
        g = g.sort_values("time")
        lag = g[["time"] + trend_cols].copy()
        lag["time"] = lag["time"] + pd.Timedelta(hours=TREND_H)
        m = pd.merge_asof(g[["time"]], lag, on="time", direction="backward", tolerance=pd.Timedelta("30min"))
        for c in trend_cols:
            g[f"{c}__d24"] = g[c].to_numpy() - m[c].to_numpy()
        parts.append(g)
    d = pd.concat(parts).sort_values(["fruit_uid", "time"]).reset_index(drop=True)
    feats["rgb"] += [f"{c}__d24" for c in REL_RGB if c in d]
    feats["thermal"] += [f"{c}__d24" for c in REL_THERMAL if c in d]
    feats["rgb"] = [c for c in RGB_BASE if c in d] + feats["rgb"]
    feats["thermal"] = [c for c in THERMAL_BASE if c in d] + feats["thermal"]
    feats["env"] = [c for c in ENV_BASE if c in d]
    feats["firm"] = [c for c in FIRM_BASE if c in d] + feats["firm"] + (["firm_last_h_ago"] if "firm_last_h_ago" in d else [])
    # trend 24h chua du du lieu trong 24h dau -> 0 (chua co thay doi quan sat duoc)
    d24 = [c for c in d.columns if c.endswith("__d24")]
    d[d24] = d[d24].fillna(0.0)
    # do cung: truoc lan do dau tien -> gia tri luc dau chua biet; dien bang trung binh lan do dau cua cac qua train sau
    # (o day de NaN; bo impute trong mo hinh se lo, fit theo fold)
    # loc
    keep = np.ones(len(d), bool)
    if exclude_qc and "qc_exclude_suggest" in d:
        keep &= d["qc_exclude_suggest"].fillna(0).to_numpy() == 0
    keep &= d["rul_lower_bound"].to_numpy() >= 0          # bo sau EOL / sau lan kiem tra cuoi
    keep &= d["t_h"].to_numpy() >= 1.0                     # 1 gio dau chua lam muot du
    d = d[keep].reset_index(drop=True)
    d["event"] = d["event_observed"].astype(bool)
    d["y"] = np.where(d["event"], d["rul"], np.nan)
    d["y_lb"] = d["rul_lower_bound"]
    d["life_h"] = d["t_h"] + d["y_lb"]                     # tong tuoi tho (event) hoac can duoi (censored)
    return d, feats


def subsample(d: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Giu frame tren luoi thoi gian deu (vd moi 30 phut) cho moi qua."""
    step = pd.Timedelta(minutes=minutes)
    slot = (d["time"] - d["time"].min()) // step
    return d.loc[~pd.DataFrame({"u": d["fruit_uid"], "s": slot}).duplicated()].reset_index(drop=True)


def cap_censored_lb(tr: pd.DataFrame) -> pd.DataFrame:
    """Neu RUL_LB_CAP=1: voi qua bi kiem duyet trong tap train, chi ep can duoi toi tuoi tho dai nhat da quan sat
    trong cac qua co su kien cua CHINH tap train (khong dung qua test). Mot qua song lau hon moi qua hong khong
    cho biet them gi ve thoi diem hong, nhung neu ep du can duoi no keo du doan cua moi qua len (vong 5)."""
    if os.environ.get("RUL_LB_CAP") != "1" or "event" not in tr:
        return tr
    ev = tr["event"].to_numpy(bool)
    if not ev.any() or ev.all():
        return tr
    tmax = float(tr.loc[ev].groupby("fruit_uid")["life_h"].first().max())
    tr = tr.copy()
    cap = np.maximum(tmax - tr["t_h"].to_numpy(float), 0.0)
    lb = tr["y_lb"].to_numpy(float)
    tr.loc[~ev, "y_lb"] = np.minimum(lb[~ev], cap[~ev])
    tr.loc[~ev, "life_h"] = tr.loc[~ev, "t_h"] + tr.loc[~ev, "y_lb"]
    return tr
