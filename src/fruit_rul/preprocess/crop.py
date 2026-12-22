"""Cat tung qua thanh anh vuong co dinh kich thuoc, xoay truc chinh ve nam ngang, xoa nen."""
from __future__ import annotations
import cv2
import numpy as np


def principal_angle(mask: np.ndarray) -> float:
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    return ang if w >= h else ang + 90.0


def crop_fruit(bgr: np.ndarray, mask: np.ndarray, size: int = 256, pad_frac: float = 0.08,
               align: bool = True, mask_background: bool = True) -> tuple[np.ndarray, np.ndarray]:
    m = mask.astype(np.uint8)
    img = bgr
    if align:
        ys, xs = np.nonzero(m)
        cx, cy = xs.mean(), ys.mean()
        R = cv2.getRotationMatrix2D((float(cx), float(cy)), principal_angle(m), 1.0)
        img = cv2.warpAffine(bgr, R, (bgr.shape[1], bgr.shape[0]), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
        m = cv2.warpAffine(m, R, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * (1 + 2 * pad_frac))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = np.full((side, side, 3), 255, np.uint8)
    cm = np.zeros((side, side), np.uint8)
    sx0, sy0 = cx - side // 2, cy - side // 2
    ix0, iy0 = max(0, sx0), max(0, sy0)
    ix1, iy1 = min(img.shape[1], sx0 + side), min(img.shape[0], sy0 + side)
    canvas[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0] = img[iy0:iy1, ix0:ix1]
    cm[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0] = m[iy0:iy1, ix0:ix1]
    if mask_background:
        canvas[cm == 0] = 0
    canvas = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    cm = cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST)
    return canvas, cm
