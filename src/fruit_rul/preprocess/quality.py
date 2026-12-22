"""Kiem tra chat luong frame: do net, so qua, qua cham mep, dien tich bat thuong."""
from __future__ import annotations
import cv2
import numpy as np


def sharpness(bgr: np.ndarray) -> float:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def exposure_stats(bgr: np.ndarray) -> dict:
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return {"mean_gray": float(g.mean()), "sat_frac": float((g >= 250).mean()), "dark_frac": float((g <= 5).mean())}


def frame_flags(n_found: int, expected: int | None, sharp: float, sharp_median: float | None, cfg: dict) -> list[str]:
    q = cfg.get("quality", {})
    flags = []
    if expected and n_found != expected:
        flags.append(f"count_{n_found}_of_{expected}")
    if sharp_median and sharp < q.get("max_blur_laplacian_var_drop", 0.5) * sharp_median:
        flags.append("blurry")
    return flags


def area_outliers(df, cfg: dict, id_col="fruit_id", area_col="area_px"):
    """Danh dau qua co dien tich lech xa median cua chinh no (che khuat, tay nguoi, phan doan sai)."""
    q = cfg.get("quality", {})
    med = df.groupby(id_col)[area_col].transform("median")
    r = df[area_col] / med
    return (r < q.get("min_fruit_area_ratio", 0.6)) | (r > q.get("max_fruit_area_ratio", 1.4))
