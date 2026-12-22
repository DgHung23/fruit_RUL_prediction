"""Ra soat toan bo anh RGB tim frame bi tac dong luc do do cung va qua nam ngoai khung.

Chay SAU run_preprocess.py (dung features.csv). Ba loai dau hieu:
  1. transient: frame khac han CA frame truoc va frame sau (tay/dung cu trong anh, qua dang bi cam
     dung luc chup). Do bang min(|I - I_truoc|, |I - I_sau|) tren anh thu nho, tru do lech chung (anh sang).
  2. moved: tam qua dich > handling.centroid_shift_px so voi frame truoc (qua bi lay ra/dat lai, xoay).
     Kem do doi dien tich, truc chinh, huong de biet qua bi xoay mat hay chi dich cho.
  3. border: qua cham mep anh (touches_border) -> mot phan qua nam ngoai khung, dac trung hinh dang/mau lech.

Ket qua:
  data/interim/<loai>/<session>/handling_qc.csv  (1 dong / frame)
  data/interim/<loai>/<session>/handling_qc_fruit.csv (1 dong / qua / frame bi danh dau)
  reports/figures/08_frame_bi_tac_dong.jpg (anh ghep cac frame bi danh dau, kem frame truoc/sau)

Vi du:
  python scripts/qc_handling.py --session 20261208_181219_MANGO_01 --workers 4
"""
import argparse, sys
from pathlib import Path
from multiprocessing import Pool
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fruit_rul.config import load_config
from fruit_rul.io.session import load_session

SMALL = (240, 135)  # anh thu nho 1/8


def _small(p):
    bgr = cv2.imread(p)
    if bgr is None:
        return None
    s = cv2.resize(bgr, SMALL, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(s, cv2.COLOR_BGR2LAB).astype(np.int16)


def transient_scores(stack: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """stack: (N, h, w, 3) Lab. Tra ve ti le pixel thay doi tam thoi va p99 cua do thay doi."""
    n = len(stack)
    frac, p99 = np.zeros(n), np.zeros(n)
    for i in range(1, n - 1):
        a = np.abs(stack[i] - stack[i - 1]).sum(-1)
        b = np.abs(stack[i] - stack[i + 1]).sum(-1)
        m = np.minimum(a, b).astype(np.float32)
        m -= np.median(m)          # bo thay doi deu toan anh (anh sang)
        frac[i] = float((m > thr).mean())
        p99[i] = float(np.percentile(m, 99))
    return frac, p99


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--transient-thr", type=float, default=40.0, help="nguong tong |dL|+|da|+|db| tren anh thu nho")
    ap.add_argument("--transient-frac", type=float, default=0.003, help="ti le pixel toi thieu de danh dau transient")
    a = ap.parse_args()
    cfg = load_config(ROOT, a.session)
    fruit = cfg["fruit"]
    raw = ROOT / cfg["paths"]["raw"] / fruit / a.session
    interim = ROOT / cfg["paths"]["interim"] / fruit / a.session
    feats = pd.read_csv(ROOT / cfg["paths"]["processed"] / fruit / a.session / "features.csv")
    sess = load_session(raw)
    fr = sess.frames(only_available=True).sort_values("index").reset_index(drop=True)
    paths = fr["rgb_path"].tolist()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            smalls = pool.map(_small, paths, chunksize=16)
    else:
        smalls = [_small(p) for p in paths]
    stack = np.stack([s if s is not None else np.zeros((SMALL[1], SMALL[0], 3), np.int16) for s in smalls])
    frac, p99 = transient_scores(stack, a.transient_thr)

    # --- theo qua: dich tam, doi dien tich/huong so voi frame truoc ---
    f = feats.sort_values(["fruit_id", "index"]).copy()
    g = f.groupby("fruit_id")
    f["area_ratio_prev"] = f["area_px"] / g["area_px"].shift()
    f["major_ratio_prev"] = f["major_px"] / g["major_px"].shift()
    f["area_ratio_med"] = f["area_px"] / g["area_px"].transform(lambda s: s.rolling(25, center=True, min_periods=5).median())
    shift_thr = cfg["handling"]["centroid_shift_px"]
    f["moved"] = f["shift_px"] > shift_thr
    f["shape_jump"] = (f["area_ratio_med"] - 1).abs() > 0.06
    per_frame = f.groupby("index").agg(
        moved_fruits=("moved", lambda s: ";".join(sorted(f.loc[s.index][s]["fruit_id"]))),
        border_fruits=("touches_border", lambda s: ";".join(sorted(f.loc[s.index][s.astype(bool)]["fruit_id"]))),
        shape_jump_fruits=("shape_jump", lambda s: ";".join(sorted(f.loc[s.index][s]["fruit_id"]))),
        max_shift_px=("shift_px", "max"))
    out = fr[["index", "time"]].copy()
    out["stem"] = [Path(p).stem for p in paths]
    out["transient_frac"] = frac
    out["transient_p99"] = p99
    out["transient"] = out["transient_frac"] > a.transient_frac
    out = out.merge(per_frame, left_on="index", right_index=True, how="left")
    for c in ("moved_fruits", "border_fruits", "shape_jump_fruits"):
        out[c] = out[c].fillna("")
    out["qc_handling"] = np.select(
        [out["transient"], out["moved_fruits"] != "", out["border_fruits"] != "", out["shape_jump_fruits"] != ""],
        ["transient", "moved", "border", "shape_jump"], default="ok")
    out.to_csv(interim / "handling_qc.csv", index=False)
    cols = ["index", "time", "fruit_id", "cx", "cy", "shift_px", "area_px", "area_ratio_prev", "area_ratio_med",
            "major_ratio_prev", "moved", "shape_jump", "touches_border", "segment_id"]
    flagged = f[f["moved"] | f["shape_jump"] | f["touches_border"].astype(bool)][cols]
    flagged.to_csv(interim / "handling_qc_fruit.csv", index=False)

    # --- anh ghep: frame transient / moved kem frame truoc va sau ---
    sel = out.index[(out["transient"]) | (out["moved_fruits"] != "")].tolist()
    if sel:
        tiles = []
        for i in sel[:24]:
            row = []
            for j in (i - 1, i, i + 1):
                j = min(max(j, 0), len(paths) - 1)
                im0 = cv2.imread(paths[j])
                im = cv2.resize(im0, (480, 270)) if im0 is not None else np.full((270, 480, 3), 128, np.uint8)  # file rong (vd luc dich vu khoi dong lai)
                cv2.putText(im, str(out.loc[j, "time"])[5:16], (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 0, 255) if j == i else (60, 60, 60), 2)
                row.append(im)
            tiles.append(np.hstack(row))
        fig = ROOT / "reports" / "figures" / "08_frame_bi_tac_dong.jpg"
        cv2.imwrite(str(fig), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(out["qc_handling"].value_counts().to_string())
    print(out[out["qc_handling"] != "ok"].groupby("qc_handling")["time"].agg(["min", "max", "count"]).to_string())


if __name__ == "__main__":
    main()
