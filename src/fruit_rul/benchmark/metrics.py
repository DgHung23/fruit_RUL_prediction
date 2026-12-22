"""Chi so danh gia RUL (gio) cho benchmark.

Qua co su kien (event): RMSE, MAE, MAE 48 gio cuoi, diem PHM08 bat doi xung (d tinh theo NGAY),
alpha-accuracy (|loi| <= alpha * RUL that), sai so tuong doi.
Qua bi kiem duyet: ty le du doan >= can duoi (dung chieu) va vi pham trung binh max(0, can duoi - du doan).
Thu hang giua cac qua: C-index theo moc thoi gian (landmark), chi so sanh cac qua con song tai cung thoi diem.
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def phm_score(err_h: np.ndarray, unit_h: float = 24.0) -> float:
    """Saxena et al. 2008: s = sum(exp(-d/13)-1 neu d<0, exp(d/10)-1 neu d>=0), d = du doan - that.
    Hang so goc cho chu ky dong co; o day d doi sang ngay va lay trung binh tren so mau."""
    d = np.asarray(err_h) / unit_h
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.mean(s))


def event_metrics(y: np.ndarray, p: np.ndarray, alpha: float = 0.3, late_h: float = 48.0) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    late = y <= late_h
    nz = y > 1.0
    return {
        "rmse_h": float(np.sqrt(np.mean(e ** 2))),
        "mae_h": float(np.mean(np.abs(e))),
        "bias_h": float(np.mean(e)),
        "mae_late48_h": float(np.mean(np.abs(e[late]))) if late.any() else np.nan,
        "phm_day": phm_score(e),
        "alpha_acc": float(np.mean(np.abs(e[nz]) <= alpha * y[nz])) if nz.any() else np.nan,
        "n": int(len(y)),
    }


def censored_metrics(lb: np.ndarray, p: np.ndarray) -> dict:
    lb, p = np.asarray(lb, float), np.asarray(p, float)
    return {"lb_satisfied": float(np.mean(p >= lb)), "lb_violation_h": float(np.mean(np.maximum(0, lb - p))),
            "n": int(len(lb))}


def landmark_cindex(df: pd.DataFrame, pred_col: str = "pred", grid_h: float = 6.0, tol_h: float = 1.0) -> float:
    """C-index theo moc: tai moi moc t (moi grid_h gio, tinh tu dau phien), lay du doan gan nhat cua moi qua
    con song; cap (i,j) so sanh duoc khi qua i co su kien va T_i < T_j (T = tuoi tho/can duoi tuyet doi).
    So sanh thoi diem hong du doan T_hat = t_abs + pred (khu lech vai phut giua cac frame); dung thu tu:
    T_hat_i < T_hat_j; |T_hat_i - T_hat_j| < tol_h gio tinh la hoa = 0.5 (mo hinh chi dung thoi gian -> 0.5).
    Tra trung binh tren moi cap so sanh duoc (gop moi moc)."""
    conc = tot = 0.0
    tmax = df["t_abs"].max()
    for t in np.arange(grid_h, tmax, grid_h):
        snap = df[df["t_abs"] <= t].sort_values("t_abs").groupby("fruit_uid").tail(1)
        snap = snap[(t - snap["t_abs"]) <= 1.0]          # du lieu con moi (trong 1 gio)
        if len(snap) < 2:
            continue
        T = snap["T_abs"].to_numpy(); ev = snap["event"].to_numpy(); pr = (snap["t_abs"] + snap[pred_col]).to_numpy()
        for i in range(len(snap)):
            if not ev[i]:
                continue
            for j in range(len(snap)):
                if i == j or not (T[i] < T[j]):
                    continue
                tot += 1
                dd = pr[j] - pr[i]
                conc += 0.5 if abs(dd) < tol_h else (1.0 if dd > 0 else 0.0)
    return conc / tot if tot else np.nan


def summarize(pred: pd.DataFrame, pred_col: str = "pred") -> tuple[dict, pd.DataFrame]:
    """pred: cot fruit_uid, event, y, y_lb, t_abs, T_abs, pred. Tra (tong hop, bang theo qua).
    Tong hop qua co su kien = trung binh macro tren cac qua (moi qua trong so bang nhau)."""
    rows = []
    for uid, g in pred.groupby("fruit_uid"):
        if g["event"].iloc[0]:
            m = event_metrics(g["y"], g[pred_col]); m.update(fruit_uid=uid, event=True)
        else:
            m = censored_metrics(g["y_lb"], g[pred_col]); m.update(fruit_uid=uid, event=False)
        rows.append(m)
    per = pd.DataFrame(rows)
    ev = per[per["event"]]
    ce = per[~per["event"]]
    out = {k: float(ev[k].mean()) for k in ["rmse_h", "mae_h", "bias_h", "mae_late48_h", "phm_day", "alpha_acc"]}
    out["rmse_h_sd"] = float(ev["rmse_h"].std(ddof=1)) if len(ev) > 1 else np.nan
    if len(ce):
        out["lb_satisfied"] = float(ce["lb_satisfied"].mean())
        out["lb_violation_h"] = float(ce["lb_violation_h"].mean())
    out["c_index_landmark"] = landmark_cindex(pred, pred_col)
    return out, per
