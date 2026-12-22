"""Chuan hoa mau (color constancy).

Camera da khoa white balance 4500K va exposure, den on dinh, nhung van can chuan hoa vi:
(1) sau nay co nhieu dot/thiet bi/loai qua; (2) den co the troi theo thoi gian.
Dung chinh to giay trang duoi qua lam diem trang tham chieu (white_paper);
gray_world la phuong an du phong khi khong co giay trang.
Khuyen nghi dai han: dat them the mau (ColorChecker) co dinh trong khung hinh.
"""
from __future__ import annotations
import cv2
import numpy as np


def paper_reference(bgr: np.ndarray, fruit_mask: np.ndarray, cfg: dict) -> tuple[np.ndarray | None, np.ndarray]:
    c = cfg.get("color_correction", {})
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * 100.0 / 255.0
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    # chi lay vung trong hop bao cac qua (gian ra) -> phan lon la giay, it thanh hop
    ys, xs = np.nonzero(fruit_mask)
    region = np.zeros_like(fruit_mask, dtype=bool)
    if len(xs):
        h, w = fruit_mask.shape
        pad = int(0.03 * w)
        region[max(0, ys.min() - pad):min(h, ys.max() + pad), max(0, xs.min() - pad):min(w, xs.max() + pad)] = True
    else:
        region[:] = True
    bg = cv2.erode((fruit_mask == 0).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    cand = region & bg & (chroma < c.get("paper_max_chroma", 8.0)) & (L > c.get("paper_min_L", 70.0))
    if cand.sum() < 500:
        return None, cand
    # giay sang nhat (bo vung bong do qua): lay cac pixel tren phan vi 50 theo L
    thr = np.percentile(L[cand], 50)
    sel = cand & (L >= thr)
    return np.median(bgr[sel].reshape(-1, 3), axis=0), sel


def apply_gain(bgr: np.ndarray, gain) -> np.ndarray:
    g = np.asarray(gain, dtype=np.float32)
    return np.clip(bgr.astype(np.float32) * g[None, None, :], 0, 255).astype(np.uint8)


def correct(bgr: np.ndarray, fruit_mask: np.ndarray, cfg: dict, fixed_gain=None) -> tuple[np.ndarray, dict]:
    """fixed_gain: neu co (che do per=session), dung 1 he so cho ca phien -> khong them nhieu giua cac frame."""
    c = cfg.get("color_correction", {})
    method = c.get("method", "white_paper")
    info = {"method": method}
    if method == "none":
        return bgr, info
    if fixed_gain is not None:
        info.update({"gain_bgr": [round(float(v), 4) for v in fixed_gain], "per": "session"})
        frame_ref, _ = paper_reference(bgr, fruit_mask, cfg)
        if frame_ref is not None:
            info["ref_bgr"] = [round(float(v), 2) for v in frame_ref]
        return apply_gain(bgr, fixed_gain), info
    if method == "white_paper":
        ref, _ = paper_reference(bgr, fruit_mask, cfg)
        if ref is None:
            method = "gray_world"
            info["fallback"] = "gray_world"
    if method == "gray_world":
        bgmask = fruit_mask == 0
        ref = bgr[bgmask].reshape(-1, 3).mean(axis=0) if bgmask.any() else bgr.reshape(-1, 3).mean(axis=0)
        target = np.full(3, ref.mean())
    else:
        target = np.asarray(c.get("target_white", [235, 235, 235]), dtype=np.float32)
    gain = np.clip(target / np.maximum(ref, 1.0), 1.0 / c.get("max_gain", 1.5), c.get("max_gain", 1.5))
    out = apply_gain(bgr, gain)
    info.update({"ref_bgr": [round(float(v), 2) for v in ref], "gain_bgr": [round(float(v), 4) for v in gain]})
    return out, info
