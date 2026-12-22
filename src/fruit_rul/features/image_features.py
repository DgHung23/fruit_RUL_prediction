"""Dac trung mau, vet dom, hinh dang, texture cho tung qua (tinh tren anh da chuan hoa mau)."""
from __future__ import annotations
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops


def color_features(bgr: np.ndarray, mask: np.ndarray, cfg: dict) -> dict:
    f = cfg.get("features", {})
    m = cv2.erode(mask.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)  # bo vien bong/phan xa
    if m.sum() < 100:
        m = mask.astype(bool)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0][m] * 100 / 255
    a = lab[..., 1][m] - 128
    b = lab[..., 2][m] - 128
    hue = np.degrees(np.arctan2(b, a)) % 360
    chroma = np.hypot(a, b)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 0][m].astype(np.float32) * 2
    Lmed = np.median(L)
    spot = L < (Lmed - f.get("spot_L_drop", 18.0))
    # so vet dom rieng biet + mat do (Mendoza & Aguilera 2004 dung ca % dien tich nau va so dom/cm2)
    spot2d = np.zeros(m.shape, np.uint8)
    spot2d[m] = spot.astype(np.uint8)
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(spot2d, connectivity=8)
    min_px = int(f.get("spot_min_px", 20))
    spot_count = int((st[1:, cv2.CC_STAT_AREA] >= min_px).sum()) if n_cc > 1 else 0
    R, G, B = (bgr[..., 2][m].astype(np.float32), bgr[..., 1][m].astype(np.float32), bgr[..., 0][m].astype(np.float32))
    out = {
        "L_mean": float(L.mean()), "L_std": float(L.std()),
        "a_mean": float(a.mean()), "b_mean": float(b.mean()),
        "a_p10": float(np.percentile(a, 10)), "a_p90": float(np.percentile(a, 90)),
        "chroma_mean": float(chroma.mean()),
        "hue_lab_mean": float(np.degrees(np.arctan2(b.mean(), a.mean())) % 360),
        "hue_lab_p10": float(np.percentile(hue, 10)), "hue_lab_p90": float(np.percentile(hue, 90)),
        "hue_hsv_median": float(np.median(hsv)),
        "yellow_frac": float((hue < f.get("yellow_hue_max_deg", 95.0)).mean()),
        "spot_frac": float(spot.mean()),
        "spot_count": spot_count,
        "spot_density_per_10kpx": float(spot_count / (m.sum() / 1e4)),
        # chi so mau thong dung trong nghien cuu chin qua
        "a_over_b": float(a.mean() / (b.mean() + 1e-6)),
        "exg": float((2 * G - R - B).mean() / 255),             # do xanh (excess green)
        "rg_ratio": float(R.mean() / (G.mean() + 1e-6)),
    }
    return out


def shape_features(mask: np.ndarray) -> dict:
    rp = regionprops(mask.astype(np.uint8))[0]
    return {"area_px": int(rp.area), "major_px": float(rp.major_axis_length), "minor_px": float(rp.minor_axis_length),
            "eccentricity": float(rp.eccentricity), "solidity": float(rp.solidity), "perimeter_px": float(rp.perimeter)}


def texture_features(crop_bgr: np.ndarray, crop_mask: np.ndarray, levels: int = 32) -> dict:
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    m = cv2.erode(crop_mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    q = (g.astype(np.float32) / 256 * levels).astype(np.uint8)
    q[~m] = 0  # nen -> muc 0, bo cap (0,*) khoi thong ke ben duoi
    glcm = graycomatrix(q, [2, 4], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels, symmetric=True, normed=False)
    glcm[0, :, :, :] = 0
    glcm[:, 0, :, :] = 0
    glcm = glcm.astype(np.float64)
    glcm /= glcm.sum(axis=(0, 1), keepdims=True) + 1e-12
    out = {f"glcm_{p}": float(graycoprops(glcm, p).mean()) for p in ("contrast", "homogeneity", "energy", "correlation")}
    # entropy (Haralick et al. 1973), trung binh theo khoang cach/goc nhu cac thuoc tinh tren
    out["glcm_entropy"] = float(np.mean(-np.sum(glcm * np.log2(glcm + 1e-12), axis=(0, 1))))
    lap = cv2.Laplacian(g, cv2.CV_64F)
    out["lap_var_in_fruit"] = float(lap[m].var()) if m.any() else np.nan
    return out
