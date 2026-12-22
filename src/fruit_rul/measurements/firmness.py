"""Do cung (firmness) do tay bang cam bien vat ly, dung chung cho moi loai qua.

Dinh dang tho (data/raw/<loai>/firmness/*.csv), dang dai, 1 dong / 1 lan bam do:
  session_id, sheet_fruit_id, date (YYYY-MM-DD), time (HH:MM, co the trong), time_end (co the trong),
  side, region, region_order, value, uncertain (0/1), transcription_note, time_note, source_file
- side / region lay tu cau hinh `firmness.sides` / `firmness.regions` cua loai qua
  (xoai: front = mat huong len camera RGB, back = mat lung; stem = dau to gan cuong, body = than, tip = dau nhon).
- sheet_fruit_id la ma ghi tren giay (F01..); `firmness.id_map` trong cau hinh phien doi sang ID anh (M1..).

Cac buoc: load_raw -> validate -> assign_fruit_ids -> resolve_times -> aggregate -> attach_frames
          -> handling_context -> trends.  Ham nao cung thuan (khong ghi file) de test duoc.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

RAW_COLS = ["session_id", "sheet_fruit_id", "date", "time", "time_end", "side", "region", "value", "uncertain"]
TZ = "Asia/Ho_Chi_Minh"


def _utc(s) -> pd.Series:
    """Dua ve datetime64[ns, UTC] de merge_asof khong loi do khac don vi (ns/us)."""
    return pd.to_datetime(s, utc=True).astype("datetime64[ns, UTC]")


def load_raw(paths, root: str | Path = ".") -> pd.DataFrame:
    parts = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        p = Path(root) / p
        d = pd.read_csv(p, dtype={"time": str, "time_end": str, "date": str, "sheet_fruit_id": str})
        d["raw_file"] = str(p.name)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    missing = [c for c in RAW_COLS if c not in df]
    if missing:
        raise ValueError(f"file do cung thieu cot: {missing}")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["uncertain"] = df["uncertain"].fillna(0).astype(int).astype(bool)
    for c in ("time", "time_end"):
        df[c] = df[c].fillna("").astype(str).str.strip()
    return df


def validate(df: pd.DataFrame, fcfg: dict) -> list[str]:
    """Tra ve danh sach van de (rong = hop le). Khong sua du lieu."""
    issues = []
    sides, regions = fcfg.get("sides"), fcfg.get("regions")
    lo, hi = fcfg.get("value_range", [-np.inf, np.inf])
    if sides:
        bad = sorted(set(df["side"]) - set(sides))
        if bad: issues.append(f"side la: {bad}")
    if regions:
        bad = sorted(set(df["region"]) - set(regions))
        if bad: issues.append(f"region la: {bad}")
    if df["value"].isna().any():
        issues.append(f"{int(df['value'].isna().sum())} gia tri khong phai so")
    out = df[(df["value"] < lo) | (df["value"] > hi)]
    if len(out):
        issues.append(f"{len(out)} gia tri ngoai khoang {lo}-{hi}")
    key = ["session_id", "sheet_fruit_id", "date", "time", "side", "region"]
    dup = df.duplicated(key, keep=False)
    if dup.any():
        issues.append(f"{int(dup.sum())} dong trung khoa {key}")
    bad_t = ~df["time"].isin([""]) & ~df["time"].str.fullmatch(r"\d{1,2}:\d{2}")
    if bad_t.any():
        issues.append(f"{int(bad_t.sum())} o gio sai dinh dang HH:MM")
    return issues


def assign_fruit_ids(df: pd.DataFrame, id_map: dict | None) -> pd.DataFrame:
    df = df.copy()
    if id_map:
        unknown = sorted(set(df["sheet_fruit_id"]) - set(id_map))
        if unknown:
            raise ValueError(f"id_map thieu ma: {unknown}")
        df["fruit_id"] = df["sheet_fruit_id"].map(id_map)
    else:
        df["fruit_id"] = df["sheet_fruit_id"]
    return df


def resolve_times(df: pd.DataFrame, missing_time: str = "session_start", session_start=None, tz: str = TZ,
                  impute_times: dict | None = None) -> pd.DataFrame:
    """Ghep date + time -> `time` (tz). Cot khong ghi gio:
       impute_times={'YYYY-MM-DD': 'HH:MM'}  -> dien gio gia dinh cho ngay do (uu tien, time_imputed=True)
       missing_time='session_start' -> lay thoi diem bat dau phien (danh dau time_imputed=True)
       missing_time='drop'          -> bo cac dong do."""
    df = df.copy()
    has = df["time"] != ""
    imp = (~has) & df["date"].isin(list((impute_times or {}).keys()))
    if imp.any():
        df.loc[imp, "time"] = df.loc[imp, "date"].map(impute_times)
    has = df["time"] != ""
    t = pd.to_datetime(df["date"] + " " + df["time"].where(has, "00:00"), format="%Y-%m-%d %H:%M")
    df["time"] = t.dt.tz_localize(tz)
    te = df["time_end"].where(df["time_end"] != "")
    df["time_end"] = pd.to_datetime(df["date"] + " " + te.fillna("00:00"), format="%Y-%m-%d %H:%M").dt.tz_localize(tz).where(te.notna())
    df["time_imputed"] = ~has | imp
    if (~has).any():
        if missing_time == "drop":
            df = df[has].copy()
        elif missing_time == "session_start":
            if session_start is None:
                raise ValueError("can session_start de dien gio con thieu")
            ss = pd.Timestamp(session_start)
            ss = ss.tz_convert(tz) if ss.tzinfo else ss.tz_localize(tz)
            df.loc[~has, "time"] = ss
        else:
            raise ValueError(f"missing_time khong ho tro: {missing_time}")
    return df.reset_index(drop=True)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """1 dong / (qua, lan do): trung binh, min, do lech, theo mat va theo vung."""
    key = ["session_id", "fruit_id", "sheet_fruit_id", "date", "time"]
    g = df.groupby(key, sort=True)
    out = g["value"].agg(firm_mean="mean", firm_min="min", firm_max="max", firm_std="std", firm_n="size")
    out["firm_n_uncertain"] = g["uncertain"].sum()
    out["time_imputed"] = g["time_imputed"].any()
    for col, prefix in (("side", "firm_side_"), ("region", "firm_reg_")):
        p = df.pivot_table(index=key, columns=col, values="value", aggfunc="mean")
        p.columns = [f"{prefix}{c}" for c in p.columns]
        out = out.join(p)
    if {"firm_side_front", "firm_side_back"} <= set(out):
        out["firm_front_minus_back"] = out["firm_side_front"] - out["firm_side_back"]
    out = out.reset_index().sort_values(["fruit_id", "time"])
    first = out.groupby("fruit_id")["firm_mean"].transform("first")
    out["firm_mean_rel"] = out["firm_mean"] / first          # 1.0 tai lan do dau
    out["days_since_first"] = (out["time"] - out.groupby("fruit_id")["time"].transform("min")) / pd.Timedelta("1D")
    return out.reset_index(drop=True)


def attach_frames(meas: pd.DataFrame, manifest: pd.DataFrame, max_gap_min: float = 10,
                  extra_cols=("env_temperature_c", "env_humidity_pct")) -> pd.DataFrame:
    """Ghep moi lan do voi lan chup gan nhat (anh RGB/nhiet/moi truong dung chung timestamp).
    manifest can cot index, time (tz). Gap > max_gap_min -> frame_index = NaN."""
    m = manifest[["index", "time", *[c for c in extra_cols if c in manifest]]].rename(columns={"index": "frame_index", "time": "frame_time"})
    m = m.sort_values("frame_time")
    left = meas.sort_values("time").copy()
    left["_t"] = _utc(left["time"])
    m["_t"] = _utc(m["frame_time"])
    j = pd.merge_asof(left, m, on="_t", direction="nearest")
    j["frame_dt_min"] = (j["frame_time"] - j["time"]) / pd.Timedelta("1min")
    far = j["frame_dt_min"].abs() > max_gap_min
    j.loc[far, [c for c in m.columns if c != "_t"]] = np.nan
    return j.drop(columns="_t")


def attach_features(meas: pd.DataFrame, features: pd.DataFrame, cols=("hue_lab_mean", "b_mean", "yellow_frac", "spot_frac")) -> pd.DataFrame:
    """Ghep dac trung anh cua cung qua o frame DA XU LY gan nhat (co the cach xa neu moi xu ly anh mau).
    Cot feat_dt_h cho biet khoang cach de loc."""
    f = features[["fruit_id", "index", "time", *[c for c in cols if c in features]]].rename(
        columns={"index": "feat_index", "time": "feat_time", **{c: f"img_{c}" for c in cols}})
    f["_t"] = _utc(f["feat_time"])
    left = meas.copy(); left["_t"] = _utc(left["time"])
    j = pd.merge_asof(left.sort_values("_t"), f.sort_values("_t"), on="_t", by="fruit_id", direction="nearest")
    j["feat_dt_h"] = (j["feat_time"] - j["time"]) / pd.Timedelta("1h")
    return j.drop(columns="_t")


def handling_windows(features: pd.DataFrame) -> pd.DataFrame:
    """Tu features.csv (cot handled, index, time): khoang (frame truoc, frame co su kien] noi pipeline thay qua bi dich."""
    fr = features.groupby("index").agg(time=("time", "first"), handled=("handled", "first")).sort_index().reset_index()
    fr["time"] = pd.to_datetime(fr["time"], format="ISO8601")
    fr["prev_index"], fr["prev_time"] = fr["index"].shift(), fr["time"].shift()
    w = fr[fr["handled"].astype(bool)][["prev_index", "index", "prev_time", "time"]]
    return w.rename(columns={"index": "to_index", "time": "to_time", "prev_time": "from_time", "prev_index": "from_index"}).reset_index(drop=True)


def handling_context(meas: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Gan nhan lan do nam trong khoang cam qua nao (neu co)."""
    df = meas.copy()
    lab = []
    for t in df["time"]:
        hit = windows[(windows["from_time"] < t) & (t <= windows["to_time"])]
        lab.append(f"{int(hit.iloc[0]['from_index'])}->{int(hit.iloc[0]['to_index'])}" if len(hit) else "")
    df["in_handling_window"] = lab
    return df


def trends(long: pd.DataFrame, by=("fruit_id", "side", "region")) -> pd.DataFrame:
    """Xu huong theo nhom: lay trung binh cac diem cua nhom o moi lan do, roi tinh gia tri dau/cuoi,
    thay doi, % thay doi, do doc (don vi/ngay, hoi quy tuyen tinh tren cac lan do)."""
    by = list(by)
    per = long.groupby(by + ["time"]).agg(value=("value", "mean"), n=("value", "size"), n_unc=("uncertain", "sum")).reset_index()
    rows = []
    for k, g in per.sort_values("time").groupby(by):
        x = (g["time"] - g["time"].min()) / pd.Timedelta("1D")
        y = g["value"].astype(float)
        slope = np.polyfit(x, y, 1)[0] if x.nunique() >= 2 else np.nan
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(by, k)), "n_times": len(g), "n_values": int(g["n"].sum()), "first": y.iloc[0], "last": y.iloc[-1],
                     "change": y.iloc[-1] - y.iloc[0], "pct_change": 100 * (y.iloc[-1] - y.iloc[0]) / y.iloc[0],
                     "slope_per_day": slope, "n_uncertain": int(g["n_unc"].sum())})
    return pd.DataFrame(rows)


def last_before(frames: pd.DataFrame, meas: pd.DataFrame, cols=("firm_mean", "firm_side_front", "firm_min")) -> pd.DataFrame:
    """Gan cho moi (qua, frame) lan do cung GAN NHAT TRUOC hoac dung luc frame (khong nhin tuong lai).
    Them firm_last_h_ago. Dung lam dac trung phu / nhan trung gian cho dataset."""
    m = meas[["session_id", "fruit_id", "time", *cols]].rename(columns={"time": "firm_time", **{c: f"{c}_last" for c in cols}})
    m["_t"] = _utc(m["firm_time"])
    f = frames.copy(); f["_t"] = _utc(f["time"]); f["_ord"] = np.arange(len(f))
    parts = []
    for key, g in f.groupby(["session_id", "fruit_id"], sort=False):
        mm = m[(m["session_id"] == key[0]) & (m["fruit_id"] == key[1])].drop(columns=["session_id", "fruit_id"])
        g = g.sort_values("_t")
        parts.append(pd.merge_asof(g, mm.sort_values("_t"), on="_t", direction="backward") if len(mm) else g)
    out = pd.concat(parts).sort_values("_ord")
    if "firm_time" in out:
        out["firm_last_h_ago"] = (out["_t"] - pd.to_datetime(out["firm_time"], utc=True)) / pd.Timedelta("1h")
        out = out.drop(columns="firm_time")
    return out.drop(columns=["_t", "_ord"]).reset_index(drop=True)


def _spearman(a, b) -> float:
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def grid_mapping_check(long: pd.DataFrame, features: pd.DataFrame, sheet_grid, image_grid,
                       feature: str = "hue_lab_mean", side: str | None = None) -> pd.DataFrame:
    """Kiem tra cach doi ma tren giay -> ID anh bang du lieu: voi moi phep bien doi luoi
    (giu nguyen, xoay 180, lat ngang, lat doc), tinh tuong quan hang giua do doc do cung tung qua
    va do doc dac trung mau cua qua anh tuong ung, chi tren khoang thoi gian co do cung.
    Phep dung thuong cho tuong quan duong cao nhat (qua mem nhanh = qua doi mau nhanh)."""
    S, I = np.array(sheet_grid), np.array(image_grid)
    if S.shape != I.shape:
        raise ValueError("sheet_grid va image_grid phai cung kich thuoc")
    sub = long if side is None else long[long["side"] == side]
    per = sub.groupby(["sheet_fruit_id", "time"])["value"].mean().reset_index()
    fs = {k: np.polyfit((g["time"] - g["time"].min()) / pd.Timedelta("1D"), g["value"], 1)[0]
          for k, g in per.groupby("sheet_fruit_id")}
    f = features.copy(); f["time"] = pd.to_datetime(f["time"], utc=True)
    t0, t1 = pd.to_datetime(sub["time"], utc=True).min(), pd.to_datetime(sub["time"], utc=True).max()
    f = f[(f["time"] >= t0 - pd.Timedelta("1h")) & (f["time"] <= t1 + pd.Timedelta("3h"))]
    hs = {k: np.polyfit((g["time"] - g["time"].min()) / pd.Timedelta("1D"), g[feature], 1)[0] for k, g in f.groupby("fruit_id")}
    cands = {"identity": I, "rot180": I[::-1, ::-1], "flip_lr": I[:, ::-1], "flip_ud": I[::-1, :]}
    rows = []
    for name, G in cands.items():
        mp = dict(zip(S.ravel(), G.ravel()))
        keys = [k for k in S.ravel() if k in fs and mp[k] in hs]
        rows.append({"transform": name, "mapping": " ".join(f"{k}={mp[k]}" for k in S.ravel()),
                     "spearman": _spearman([fs[k] for k in keys], [hs[mp[k]] for k in keys]), "n": len(keys)})
    return pd.DataFrame(rows).sort_values("spearman", ascending=False).reset_index(drop=True)
