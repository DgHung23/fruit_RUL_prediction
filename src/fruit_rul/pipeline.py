"""Pipeline tien xu ly 1 phien: anh RGB + anh nhiet + moi truong -> bang dac trung theo (qua, thoi diem).

Cac buoc (moi buoc la 1 ham thuan, co the thay the theo loai qua qua file cau hinh):
  1. Doc frame, kiem tra chat luong (do net, phoi sang)
  2. Phan doan qua (Lab chroma + Otsu) -> tung qua (connected components)
  3. Gan ID theo luoi (hang/cot) -> M1..M6
  4. Chuan hoa mau bang giay trang (white reference)
  5. Cat qua (xoay truc chinh, 256x256, xoa nen) -> luu crop cho mo hinh CNN
  6. Dac trung mau / vet dom / hinh dang / texture
  7. Anh nhiet: dang ky affine RGB->nhiet, thong ke ROI tung qua
  8. Moi truong: lam sach, resample 5 phut, VPD, trung binh truot, do-gio tich luy
  9. Phat hien su kien cam qua (dich tam) -> segment_id; co QC
 10. (Khi co nhan) gan EOL -> RUL, chia tap theo qua
"""
from __future__ import annotations
import json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from .io.session import load_session, read_thermal
from .preprocess import segmentation as seg, identity, color, quality, crop as cropm, thermal as th
from .features import image_features as imf, env_features as envf


def session_gain(frames: pd.DataFrame, cfg: dict, n: int = 24):
    """Uoc luong 1 he so can bang trang cho ca phien tu median giay trang tren n frame rai deu."""
    refs = []
    for p in frames["rgb_path"].iloc[np.linspace(0, len(frames) - 1, min(n, len(frames))).astype(int)]:
        bgr = cv2.imread(p)
        if bgr is None:
            continue
        fg, _ = seg.foreground_mask(bgr, cfg)
        r, _ = color.paper_reference(bgr, fg, cfg)
        if r is not None:
            refs.append(r)
    if not refs:
        return None
    ref = np.median(np.array(refs), axis=0)
    c = cfg.get("color_correction", {})
    tgt = np.asarray(c.get("target_white", [235, 235, 235]), dtype=np.float32)
    return np.clip(tgt / np.maximum(ref, 1), 1 / c.get("max_gain", 1.5), c.get("max_gain", 1.5))


def process_frame(bgr: np.ndarray, cfg: dict, fixed_gain=None) -> dict:
    expected = cfg.get("expected_per_tray")
    layout = cfg.get("layout")
    fg, seg_info = seg.foreground_mask(bgr, cfg)
    objs = seg.instances(fg, cfg, expected)
    if layout:
        objs = identity.assign_grid_ids(objs, layout)
    corr, cinfo = color.correct(bgr, fg, cfg, fixed_gain)
    return {"objs": objs, "fg": fg, "seg": seg_info, "corrected": corr, "color": cinfo,
            "sharpness": quality.sharpness(bgr), **quality.exposure_stats(bgr)}


def overlay(bgr: np.ndarray, objs: list[dict]) -> np.ndarray:
    vis = bgr.copy()
    for o in objs:
        cnts, _ = cv2.findContours(o["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), 4)
        cx, cy = map(int, o["centroid"])
        cv2.putText(vis, str(o.get("fruit_id")), (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (255, 0, 0), 6)
    return vis


def _mask_to_contours(mask: np.ndarray):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return (mask.shape, cnts)


def _contours_to_mask(packed) -> np.ndarray:
    shape, cnts = packed
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, cnts, -1, 1, thickness=-1)
    return m.astype(bool)


def _grid_ids_thermal(objs, layout):
    objs = identity.assign_grid_ids(objs, layout)
    return {o["fruit_id"]: o["centroid"] for o in objs if o.get("fruit_id")}


def estimate_thermal_affine(sess, rgb_centroids: dict, cfg: dict):
    """rgb_centroids: {index: {fruit_id: (x,y)}}.
    B1: gop diem tu moi frame co tuong phan nhiet ro -> affine chung A.
    B2: tung frame co tuong phan -> do lech tinh tien con lai (dx, dy) = median(tam blob - tam RGB chieu qua A).
        Do lech nay thay doi khi gia camera bi xe dich luc cam qua (quan sat: ~6 px nhiet giua ngay 1 va ngay 4),
        nen frame khong co tuong phan se muon do lech cua frame gan nhat trong cung doan (segment)."""
    layout, expected = cfg["layout"], cfg.get("expected_per_tray")
    per = {}
    for idx, cents in rgb_centroids.items():
        row = sess.manifest.loc[sess.manifest["index"] == idx].iloc[0]
        p = sess.thermal_path(row)
        if p is None or "_temp" not in p.name:
            continue
        blobs, pol = th.segment_thermal(read_thermal(p), expected)
        if not blobs:
            continue
        tc = _grid_ids_thermal(blobs, layout)
        pairs = [(cents[f], tc[f]) for f in cents if f in tc]
        if len(pairs) >= 3:
            per[int(idx)] = (pairs, pol)
    src = np.array([a for v in per.values() for a, _ in v[0]])
    dst = np.array([b for v in per.values() for _, b in v[0]])
    if len(src) < 6:
        return None, {}, {"frames_used": list(per), "n_points": len(src)}
    A = th.fit_rgb_to_thermal(src, dst)
    proj = lambda pts: np.c_[pts, np.ones(len(pts))] @ A.T
    offsets = {}
    for idx, (pairs, pol) in per.items():
        a = np.array([x for x, _ in pairs]); b = np.array([y for _, y in pairs])
        offsets[idx] = np.median(b - proj(a), axis=0)
    res = np.linalg.norm(proj(src) - dst, axis=1)
    res_after = np.concatenate([np.linalg.norm(proj(np.array([x for x, _ in per[i][0]])) + offsets[i]
                                               - np.array([y for _, y in per[i][0]]), axis=1) for i in per])
    return A, offsets, {"frames_used": [[i, per[i][1]] for i in per], "n_points": int(len(src)),
                        "residual_px_mean_global": float(res.mean()), "residual_px_mean_after_offset": float(res_after.mean()),
                        "offsets": {int(k): [round(float(v[0]), 2), round(float(v[1]), 2)] for k, v in offsets.items()},
                        "affine": A.tolist()}


def pick_offset(idx: int, offsets: dict, seg_of: dict):
    """Do lech cua chinh frame; neu khong co, lay frame gan nhat cung segment; neu khong, frame gan nhat."""
    if idx in offsets:
        return offsets[idx], "own"
    same = [k for k in offsets if seg_of.get(k) == seg_of.get(idx)]
    pool, src = (same, "segment") if same else (list(offsets), "nearest")
    if not pool:
        return np.zeros(2), "none"
    k = min(pool, key=lambda k: abs(k - idx))
    return offsets[k], f"{src}:{k}"


_CTX: dict = {}


def _init_worker(ctx: dict):
    global _CTX
    _CTX = ctx
    cv2.setNumThreads(1)


def _log_iter(it, verbose):
    for r in it:
        if verbose and r[5]:
            print(r[5], flush=True)
        yield r


def _frame_job(job):
    """Xu ly 1 frame (chay duoc trong process con). Tra ve ban ghi QC, ban ghi tung qua, tam qua, vien qua."""
    idx, rgb_path, ftime = job
    c = _CTX
    cfg, out_interim, out_processed = c["cfg"], Path(c["out_interim"]), Path(c["out_processed"])
    fcfg = cfg.get("features", {})
    bgr = cv2.imread(rgb_path)
    if bgr is None:
        return idx, {"index": idx, "error": "unreadable"}, [], None, None, f"[{idx}] khong doc duoc anh"
    r = process_frame(bgr, cfg, c["gain"])
    stem = Path(rgb_path).stem
    frec = {"index": idx, "time": ftime, "stem": stem, "n_found": len(r["objs"]),
            "seg_threshold": r["seg"]["threshold"], "sharpness": r["sharpness"], "mean_gray": r["mean_gray"],
            "sat_frac": r["sat_frac"], "paper_ref_bgr": r["color"].get("ref_bgr"),
            "wb_gain_bgr": r["color"].get("gain_bgr"), "color_fallback": r["color"].get("fallback")}
    if c["save_overlays"]:
        cv2.imwrite(str(out_interim / "overlays" / f"{stem}.jpg"), cv2.resize(overlay(bgr, r["objs"]), (960, 540)))
    cents = {o["fruit_id"]: o["centroid"] for o in r["objs"] if o.get("fruit_id")}
    # Luu vien (contour) thay vi mask full-res: ~2000 frame x 6 qua x 2 MB se tran RAM
    conts = {o["fruit_id"]: _mask_to_contours(o["mask"]) for o in r["objs"] if o.get("fruit_id")}
    recs = []
    for o in r["objs"]:
        fid = o.get("fruit_id")
        rec = {"session_id": c["session_id"], "fruit": cfg.get("fruit"), "fruit_id": fid, "index": idx,
               "time": ftime, "elapsed_h": (ftime - c["start"]) / pd.Timedelta("1h"),
               "cx": o["centroid"][0], "cy": o["centroid"][1], "touches_border": o["touches_border"]}
        rec.update(imf.shape_features(o["mask"]))
        rec.update(imf.color_features(r["corrected"], o["mask"], cfg))
        raw = imf.color_features(bgr, o["mask"], cfg)
        rec.update({f"raw_{k}": raw[k] for k in ("L_mean", "a_mean", "b_mean", "hue_lab_mean")})
        c_img, c_m = cropm.crop_fruit(r["corrected"], o["mask"], cfg["crop"]["size"], cfg["crop"]["pad_frac"],
                                      mask_background=cfg["crop"].get("mask_background", True))
        rec.update(imf.texture_features(c_img, c_m, fcfg.get("glcm_levels", 32)))
        if c["save_crops"] and fid:
            d = out_processed / "crops" / str(fid)
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{stem}.png"), c_img)
            rec["crop_path"] = str((d / f"{stem}.png").relative_to(out_processed))
        recs.append(rec)
    msg = f"[{idx}] {stem}: {len(r['objs'])} qua, nguong chroma={r['seg']['threshold']:.1f}"
    return idx, frec, recs, cents, conts, msg


def process_session(session_dir, cfg: dict, out_interim, out_processed, save_crops=True, save_overlays=True,
                    max_frames: int | None = None, verbose=True, workers: int = 1) -> pd.DataFrame:
    sess = load_session(session_dir)
    if workers and workers > 1:
        cv2.setNumThreads(1)   # tranh treo process con khi fork sau khi OpenCV da mo thread pool
    out_interim, out_processed = Path(out_interim), Path(out_processed)
    (out_interim / "overlays").mkdir(parents=True, exist_ok=True)
    frames = sess.frames(only_available=True)
    if max_frames:
        frames = frames.iloc[:max_frames]
    start = sess.manifest["time"].min()
    fcfg = cfg.get("features", {})
    recs, frecs, masks_cache, rgb_cents = [], [], {}, {}
    gain = None
    if cfg.get("color_correction", {}).get("per", "session") == "session" and cfg.get("color_correction", {}).get("method") == "white_paper":
        gain = session_gain(frames, cfg)
        (out_interim / "session_wb_gain.json").write_text(json.dumps({"gain_bgr": None if gain is None else gain.tolist()}))
    jobs = [(int(fr["index"]), fr["rgb_path"], fr["time"]) for _, fr in frames.iterrows()]
    ctx = dict(session_id=sess.session_id, start=start, cfg=cfg, gain=gain, out_interim=str(out_interim),
               out_processed=str(out_processed), save_crops=save_crops, save_overlays=save_overlays)
    workers = max(1, int(workers or 1))
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(ctx,)) as pool:
            results = pool.imap(_frame_job, jobs, chunksize=4)
            results = list(_log_iter(results, verbose))
    else:
        _init_worker(ctx)
        results = list(_log_iter(map(_frame_job, jobs), verbose))
    for idx, frec, frecs_objs, cents, conts, _msg in results:
        frecs.append(frec)
        if cents is None:
            continue
        rgb_cents[idx] = cents
        masks_cache[idx] = conts
        recs.extend(frecs_objs)
    df = pd.DataFrame(recs)
    fdf = pd.DataFrame(frecs)
    # --- QC theo phien ---
    med_sharp = fdf["sharpness"].median()
    fdf["flags"] = fdf.apply(lambda x: ";".join(quality.frame_flags(x["n_found"], cfg.get("expected_per_tray"),
                                                                     x["sharpness"], med_sharp, cfg)), axis=1)
    if len(df):
        df["area_outlier"] = quality.area_outliers(df, cfg)
        df = identity.handling_events(df, cfg["handling"]["centroid_shift_px"])
    # --- Anh nhiet ---
    A, offsets, tinfo = (None, {}, {})
    if cfg.get("layout") and len(df):
        A, offsets, tinfo = estimate_thermal_affine(sess, rgb_cents, cfg)
    seg_of = df.groupby("index")["segment_id"].first().to_dict() if len(df) else {}
    (out_interim / "thermal_registration.json").write_text(json.dumps(tinfo, indent=2, default=str))
    trows = []
    for idx, fmasks in masks_cache.items():
        row = sess.manifest.loc[sess.manifest["index"] == idx].iloc[0]
        p = sess.thermal_path(row)
        if A is None or p is None or "_temp" not in p.name:
            continue
        temp = read_thermal(p)
        off, osrc = pick_offset(idx, offsets, seg_of)
        Ai = A.copy(); Ai[:, 2] += off
        rois = {fid: th.warp_mask_to_thermal(_contours_to_mask(m), Ai, temp.shape, cfg["thermal"].get("roi_erode_px", 2))
                for fid, m in fmasks.items()}
        if not rois:                      # khung khong tim thay qua nao (vd luc khay bi doi cho)
            continue
        allf = np.any(np.stack(list(rois.values())), 0)
        bg = ~cv2.dilate(allf.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        for fid, roi in rois.items():
            s = th.roi_stats(temp, roi, bg)
            trows.append({"index": idx, "fruit_id": fid, **{f"th_{k}": v for k, v in s.items()}, "th_roi_px": int(roi.sum()), "th_reg_source": osrc,
                          "th_offset_x": float(off[0]), "th_offset_y": float(off[1])})
    if trows:
        df = df.merge(pd.DataFrame(trows), on=["index", "fruit_id"], how="left")
    # them nhiet do tu manifest (toan anh) cho moi frame
    keep = ["index", "thermal_mean_c", "thermal_min_c", "thermal_max_c", "thermal_fpa_c", "thermal_skew_ms"]
    df = df.merge(sess.manifest[keep], on="index", how="left")
    # --- Moi truong ---
    if len(sess.env) and len(df):
        e5 = envf.clean_env(sess.env, cfg["env"]["resample"])
        ef = envf.env_features_at(df["time"], e5, start, cfg["env"]["rolling_hours"], cfg["env"]["base_temp_c"],
                                  cfg["env"].get("mkt_activation_kj_mol"))
        df = pd.concat([df.reset_index(drop=True), ef], axis=1)
        if "th_t_mean" in df:
            df["th_dt_env"] = df["th_t_mean"] - df["env_temperature_c"]
        e5.to_csv(out_interim / "env_5min.csv")
    out_processed.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_processed / "features.csv", index=False)
    fdf.to_csv(out_interim / "frames_qc.csv", index=False)
    return df
