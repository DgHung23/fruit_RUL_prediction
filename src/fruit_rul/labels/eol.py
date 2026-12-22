"""Gan nhan EOL va tinh RUL. Tang nay tach rieng de cam vao khi co nhan.

data/labels/eol.csv: session_id, fruit_id, eol_time (ISO, +07:00), criterion, annotator, confidence, notes
  cot tuy chon: source (anh / kiem tra bang mat / bang do cung), window_start, window_end (lan kiem tra cuoi
  chua thay dau hieu -> lan dau thay), censor_time (qua chua EOL: lan kiem tra cuoi van con tot).
RUL(t) = eol_time - t  (gio).  Qua chua toi EOL khi ket thuc quay -> du lieu bi kiem duyet phai
(right-censored): chi biet RUL > end_time - t. Giu lai cac mau nay cho mo hinh survival,
KHONG gan RUL = 0 hay bo di.
"""
from __future__ import annotations
import pandas as pd


def load_eol(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if len(df):
        df["eol_time"] = pd.to_datetime(df["eol_time"], format="ISO8601")
    return df


def attach_rul(features: pd.DataFrame, eol: pd.DataFrame, session_end, time_col="time", unit="h",
               rul_cap: float | None = None) -> pd.DataFrame:
    """rul_cap: neu co, them cot rul_pw = min(rul, rul_cap) (nhan RUL tuyen tinh tung khuc: giai doan dau
    chua co dau hieu suy giam -> RUL hang so; Basora et al. 2023, Zhang et al. 2018). rul goc van duoc giu."""
    df = features.copy()
    key = ["session_id", "fruit_id"]
    cols = key + ["eol_time"] + (["censor_time"] if "censor_time" in eol.columns else [])
    if len(eol):
        df = df.merge(eol[cols], on=key, how="left")
    else:
        df["eol_time"] = pd.NaT
    if "censor_time" not in df.columns:
        df["censor_time"] = pd.NaT
    tz = df[time_col].dt.tz
    df["eol_time"] = pd.to_datetime(df["eol_time"], utc=True)
    if tz is not None:
        df["eol_time"] = df["eol_time"].dt.tz_convert(tz)
    td = pd.Timedelta(1, unit=unit)
    df["event_observed"] = df["eol_time"].notna()
    df["rul"] = (df["eol_time"] - df[time_col]) / td
    # qua bi kiem duyet: biet con song den censor_time (lan kiem tra cuoi) neu co, khong thi den het phien quay
    cens = pd.to_datetime(df["censor_time"], utc=True)
    end = pd.Timestamp(session_end)
    if end.tzinfo is None and tz is not None:
        end = end.tz_localize(tz)
    cens = cens.fillna(end.tz_convert("UTC") if end.tzinfo else end)
    if tz is not None:
        cens = cens.dt.tz_convert(tz)
    df["rul_lower_bound"] = (cens - df[time_col]) / td  # dung cho mau bi kiem duyet
    df = df.drop(columns="censor_time")
    df.loc[df["event_observed"], "rul_lower_bound"] = df.loc[df["event_observed"], "rul"]
    df["rul_frac"] = df["rul"] / ((df["eol_time"] - df.groupby(key)[time_col].transform("min")) / td)
    df["rul_pw"] = df["rul"].clip(upper=rul_cap) if rul_cap else df["rul"]
    # sau EOL (rul<0) khong dung de huan luyen RUL
    df["after_eol"] = df["rul"] < 0
    return df
