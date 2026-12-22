"""Anh nhiet UTi120M (120x90, do C) va dang ky (registration) voi anh RGB 1920x1080.

Quan sat tren du lieu dot 1: do tuong phan qua/nen DOI DAU theo thoi gian
(qua am hon nen luc moi dat/ sau khi cam, lanh hon nen ban dem, gan nhu bang nen luc can bang).
=> Khong the luon tach qua tren anh nhiet. Cach lam:
  1) Tim cac frame co tuong phan ro (6 blob dung so luong) -> lay tam blob theo ID luoi.
  2) Uoc luong 1 phep bien doi affine RGB->nhiet co dinh (2 camera gan cung gia).
  3) Moi frame: chieu mask RGB cua tung qua sang toa do nhiet, co mon (erode) de bo vien.
"""
from __future__ import annotations
import cv2
import numpy as np


def segment_thermal(temp: np.ndarray, expected: int, min_area: int = 150) -> tuple[list[dict], str | None]:
    """Thu ca hai chieu (qua nong hon / lanh hon nen). Tra ve blob neu dung `expected` blob."""
    n = ((temp - temp.min()) / (np.ptp(temp) + 1e-6) * 255).astype(np.uint8)
    n = cv2.GaussianBlur(n, (3, 3), 0)
    best = ([], None)
    for pol, img in (("warmer", n), ("cooler", 255 - n)):
        t, m = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        m = cv2.morphologyEx((m > 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        k, lab, st, ce = cv2.connectedComponentsWithStats(m)
        objs = [{"area": int(st[i, 4]), "centroid": (float(ce[i, 0]), float(ce[i, 1])), "mask": lab == i}
                for i in range(1, k) if st[i, 4] >= min_area]
        areas = np.array([o["area"] for o in objs])
        if len(objs) == expected and areas.max() < 2.0 * areas.min():
            return objs, pol
    return best


def fit_rgb_to_thermal(rgb_pts: np.ndarray, th_pts: np.ndarray) -> np.ndarray:
    """Affine 2x3 tu toa do RGB (pixel anh goc) sang toa do nhiet."""
    A, inl = cv2.estimateAffine2D(rgb_pts.astype(np.float32), th_pts.astype(np.float32), ransacReprojThreshold=3.0)
    if A is None:
        raise RuntimeError("Khong uoc luong duoc affine RGB->nhiet")
    return A


def warp_mask_to_thermal(mask: np.ndarray, A: np.ndarray, shape=(90, 120), erode_px: int = 2) -> np.ndarray:
    m = cv2.warpAffine(mask.astype(np.uint8), A, (shape[1], shape[0]), flags=cv2.INTER_NEAREST)
    if erode_px:
        m = cv2.erode(m, np.ones((2 * erode_px + 1,) * 2, np.uint8))
    return m.astype(bool)


def roi_stats(temp: np.ndarray, roi: np.ndarray, bg: np.ndarray | None = None) -> dict:
    if roi.sum() == 0:
        return {"t_mean": np.nan, "t_p10": np.nan, "t_p90": np.nan, "t_std": np.nan, "dt_bg": np.nan}
    v = temp[roi]
    out = {"t_mean": float(v.mean()), "t_p10": float(np.percentile(v, 10)), "t_p90": float(np.percentile(v, 90)),
           "t_std": float(v.std()), "dt_bg": np.nan}
    if bg is not None and bg.sum() > 0:
        out["dt_bg"] = out["t_mean"] - float(np.median(temp[bg]))
    return out
