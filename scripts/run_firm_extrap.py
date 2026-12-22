"""Moc tham chieu "neu do duoc do cung moi ngay": RUL tu lan do Shore C gan nhat (khong dung tuong lai).
RUL(t) = max(F_last - thr, 0) / k  - (t - t_last), k = toc do mem cua chinh qua giua 2 lan do gan nhat
(neu <= 0 thi lay toc do trung binh cua cac qua train). Chay voi RUL_ALT_LABELS = nhan theo cung nguong.
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); warnings.filterwarnings("ignore")
from fruit_rul.benchmark.features import prepare, subsample
from fruit_rul.benchmark.metrics import summarize

ap = argparse.ArgumentParser(); ap.add_argument("--thr", type=float, default=45); ap.add_argument("--out", required=True)
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
d, _ = prepare(pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)); g = subsample(d, 30).reset_index(drop=True)
m = pd.read_csv(ROOT / "data/processed/mango/20261208_181219_MANGO_01/firmness_by_measurement.csv")
m["t"] = pd.to_datetime(m["time"], format="ISO8601", utc=True)
P = []
for uid, x in g.groupby("fruit_uid"):
    f = uid[-2:]; mm = m[m.fruit_id == f].sort_values("t").reset_index(drop=True)
    others = m[m.fruit_id != f]
    ks = []
    for ff, o in others.groupby("fruit_id"):
        o = o.sort_values("t"); v = o.firm_mean.to_numpy(); tt = ((o.t - o.t.iloc[0]) / pd.Timedelta("1h")).to_numpy()
        sel = (v[:-1] >= a.thr) & (v[:-1] <= a.thr + 20)
        if (tt[1:] - tt[:-1])[sel].sum() > 0: ks.append(-(v[1:] - v[:-1])[sel].sum() / (tt[1:] - tt[:-1])[sel].sum())
    kpop = np.mean(ks)
    pred = []
    for t in x["time"]:
        j = mm.index[mm.t <= t]
        if len(j) == 0: pred.append(np.nan); continue
        j = j[-1]; F = mm.firm_mean[j]; since = (t - mm.t[j]) / pd.Timedelta("1h")
        k = kpop
        if j >= 1:
            kk = -(mm.firm_mean[j] - mm.firm_mean[j - 1]) / ((mm.t[j] - mm.t[j - 1]) / pd.Timedelta("1h"))
            if kk > 0: k = 0.5 * kk + 0.5 * kpop
        pred.append(max(max(F - a.thr, 0) / k - since, 0))
    o = x[["fruit_uid", "time", "t_h", "event", "y", "y_lb", "life_h"]].copy(); o["pred"] = pred; P.append(o)
P = pd.concat(P, ignore_index=True); P["pred"] = P.pred.fillna(P.pred.median()); P["t_abs"] = P.t_h; P["T_abs"] = P.life_h
P["name"] = f"measured firmness extrapolation thr{a.thr:g}"
s, _ = summarize(P); print({k: round(v, 2) for k, v in s.items() if isinstance(v, float)})
P.to_csv(out / "predictions.csv.gz", index=False)
