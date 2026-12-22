"""Huong "chi so suc khoe" (HI): anh -> do cung Shore C uoc luong -> RUL bang ngoai suy toi nguong.

  RUL_ALT_LABELS=experiments/2026-12-21_xai/labels_firm45.csv python scripts/run_hi.py --thr 45 --out experiments/2026-12-21_hi45

Moi fold LOFO: LightGBM hoc do cung (noi suy tuyen tinh giua cac lan do) tu dac trung RGB/nhiet/t cua 5 qua train
(ca qua bi cat cung co nhan do cung). Qua test: HI_hat lam muot nhan qua (trung vi 6 gio), toc do mem di k lay tu
cac qua train (trung binh dHI/dt khi HI trong [thr, thr+20]); RUL = max(HI_hat - thr, 0) / k.
"""
from __future__ import annotations
import argparse, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")
from fruit_rul.benchmark.features import prepare, subsample
from fruit_rul.benchmark.metrics import summarize


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=45); ap.add_argument("--out", required=True)
    ap.add_argument("--mods", default="rgb,thermal,time")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ds = pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)
    d, feats = prepare(ds); g = subsample(d, 30).reset_index(drop=True); g["f"] = g.fruit_uid.str[-2:]
    m = pd.read_csv(ROOT / "data/processed/mango/20261208_181219_MANGO_01/firmness_by_measurement.csv")
    m["t"] = pd.to_datetime(m["time"], format="ISO8601", utc=True)
    ref = pd.Timestamp("2026-12-08", tz="UTC"); h = lambda s: (s - ref) / pd.Timedelta("1h")
    g["hi"] = np.nan
    for f, x in g.groupby("f"):
        mm = m[m.fruit_id == f].sort_values("t")
        g.loc[x.index, "hi"] = np.interp(h(x.time), h(mm.t), mm.firm_mean, left=np.nan, right=np.nan)
    use = sum([feats[k] if k != "time" else ["t_h"] for k in a.mods.split(",")], [])
    P = []
    for f in sorted(g.f.unique()):
        tr = g[(g.f != f) & g.hi.notna()]; te = g[g.f == f].sort_values("t_h").copy()
        r = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, n_jobs=1, verbose=-1).fit(tr[use], tr.hi)
        te["hi_hat"] = pd.Series(r.predict(te[use]), index=te.index).rolling(12, min_periods=1).median()
        # toc do mem di cua qua train trong vung [thr, thr+20]
        rates = []
        for ff in sorted(set(g.f) - {f}):
            mm = m[m.fruit_id == ff].sort_values("t"); v = mm.firm_mean.to_numpy(); tt = h(mm.t).to_numpy()
            sel = (v[:-1] >= a.thr) & (v[:-1] <= a.thr + 20)
            dv = (v[1:] - v[:-1])[sel]; dt = (tt[1:] - tt[:-1])[sel]
            if dt.sum() > 0: rates.append(-dv.sum() / dt.sum())
        k = max(np.mean(rates), 1e-3)
        te["pred"] = np.maximum(te.hi_hat - a.thr, 0) / k
        te["k"] = k
        P.append(te[["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h", "pred", "hi", "hi_hat", "k"]])
    P = pd.concat(P, ignore_index=True); P["t_abs"] = P.t_h; P["T_abs"] = P.life_h
    P["name"] = f"HI lgbm {a.mods} thr{a.thr:g}"
    s, per = summarize(P); print({k: round(v, 2) for k, v in s.items() if isinstance(v, float)})
    print("HI RMSE", P.groupby("fruit_uid").apply(lambda x: np.sqrt(np.nanmean((x.hi_hat - x.hi) ** 2))).round(1).to_dict())
    P.to_csv(out / "predictions.csv.gz", index=False); pd.DataFrame([s]).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    main()
