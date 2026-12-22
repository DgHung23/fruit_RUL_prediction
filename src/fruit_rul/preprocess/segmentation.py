"""Tach qua khoi nen (giay trang + thanh hop xam).

Phuong phap mac dinh: do bao hoa mau Lab (chroma = sqrt(a*^2 + b*^2)) + Otsu.
Nen trang/xam gan nhu khong co mau (chroma ~ 1-6), qua xanh/vang co chroma ~ 25-40,
nen hai cum tach ro va khong phu thuoc do sang -> on dinh khi qua chuyen tu xanh sang vang.
"""
from __future__ import annotations
import cv2
import numpy as np
from scipy import ndimage as ndi


def lab_chroma(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    return np.sqrt(a * a + b * b)


def _otsu_on(values: np.ndarray, scale: float) -> float:
    v8 = np.clip(values * scale, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t) / scale


def foreground_mask(bgr: np.ndarray, cfg: dict) -> tuple[np.ndarray, dict]:
    """Tra ve mask nhi phan (uint8 0/1) cung kich thuoc anh vao va thong tin nguong."""
    s = cfg.get("segmentation", {})
    method = s.get("method", "lab_chroma_otsu")
    scale = float(cfg.get("rgb", {}).get("work_scale", 0.5))
    small = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else bgr
    if method == "lab_chroma_otsu":
        val = lab_chroma(small)
        thr = max(_otsu_on(val, 4.0), float(s.get("min_chroma_floor", 10.0)))
    elif method == "hsv_saturation_otsu":
        val = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32)
        thr = max(_otsu_on(val, 1.0), 40.0)
    else:
        raise ValueError(f"segmentation.method khong hop le: {method}")
    m = (val > thr).astype(np.uint8)
    ko = int(max(3, s.get("open_kernel", 7) * scale)) | 1
    kc = int(max(3, s.get("close_kernel", 15) * scale)) | 1
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    if s.get("fill_holes", True):
        m = ndi.binary_fill_holes(m).astype(np.uint8)
    if scale != 1:
        m = cv2.resize(m, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
    return m, {"method": method, "threshold": thr}


def instances(mask: np.ndarray, cfg: dict, expected: int | None = None) -> list[dict]:
    """Tach mask thanh tung qua (connected components), bo vung nho, giu toi da `expected` vung lon nhat."""
    s = cfg.get("segmentation", {})
    h, w = mask.shape
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    min_area = float(s.get("min_area_frac", 0.01)) * h * w
    margin = int(s.get("border_margin_px", 4))
    objs = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if area < min_area:
            continue
        objs.append({
            "label": i, "area": int(area), "bbox": (int(x), int(y), int(bw), int(bh)),
            "centroid": (float(cents[i][0]), float(cents[i][1])),
            "mask": (lab == i),
            "touches_border": bool(x <= margin or y <= margin or x + bw >= w - margin or y + bh >= h - margin),
        })
    objs.sort(key=lambda o: -o["area"])
    if expected:
        objs = objs[:expected]
    return objs
