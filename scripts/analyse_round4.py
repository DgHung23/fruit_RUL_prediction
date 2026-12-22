"""Vong 4: so sanh cac mo hinh theo nhieu cach do sai so lien quan ban le.

  python scripts/analyse_round4.py

Moi dong: mot (thi nghiem, nhan). Chi so tinh tren cac qua co su kien, trung binh deu theo qua (macro):
  rmse_all      : RMSE tren ca vong doi (chi so chinh cac vong truoc)
  rmse_le48/72  : RMSE khi RUL that <= 48 / 72 gio (giai doan sap het han ban)
  rmse_cap72/96 : RMSE voi nhan va du doan cat o 72 / 96 gio (RUL tuyen tinh tung khuc)
  bacc48        : balanced accuracy cua quyet dinh "con <= 48 gio" (xa hang / giam gia)
  b0_*          : cung chi so cho moc B0 (tuoi tho trung binh train - t) duoi CUNG bo nhan
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def b0(P):
    """B0 theo fold: tuoi tho trung binh cua cac qua co su kien KHAC qua test."""
    lives = P[P["event"]].groupby("fruit_uid")["life_h"].first()
    out = np.empty(len(P))
    for f, idx in P.groupby("fruit_uid").indices.items():
        Tbar = lives.drop(f, errors="ignore").mean()
        out[idx] = np.maximum(Tbar - P["t_h"].to_numpy()[idx], 0)
    return out


def metrics(P, col="pred"):
    E = P[P["event"]]
    r = {}
    def macro(fn):
        return float(np.mean([fn(x) for _, x in E.groupby("fruit_uid")]))
    rm = lambda a, b: np.sqrt(np.mean((a - b) ** 2)) if len(a) else np.nan
    r["rmse_all"] = macro(lambda x: rm(x[col], x["y"]))
    for c in (48, 72):
        r[f"rmse_le{c}"] = float(np.nanmean([rm(x[col][x["y"] <= c], x["y"][x["y"] <= c]) for _, x in E.groupby("fruit_uid")]))
    for c in (72, 96):
        r[f"rmse_cap{c}"] = macro(lambda x: rm(np.minimum(x[col], c), np.minimum(x["y"], c)))
    # quyet dinh 48 h (gom ca qua bi cat: chac chan > 48 h khi can duoi > 48)
    known = P["event"] | (P["y_lb"] > 48)
    truth = np.where(P["event"], P["y"] <= 48, False)[known]
    pred = (P[col] <= 48).to_numpy()[known]
    tp = np.mean(pred[truth]) if truth.any() else np.nan
    tn = np.mean(~pred[~truth]) if (~truth).any() else np.nan
    r["bacc48"] = float(np.nanmean([tp, tn]))
    r["bias_all"] = float(np.mean(E[col] - E["y"]))
    return r


RUNS = [  # (ten, file du doan, loc theo ten cau hinh, nhan)
    ("CNN+RGB+nhiet (vong 2)", "2026-12-20_cnn/predictions.csv.gz", "thermal+time", "nguoi do (eol.csv)"),
    ("CNN+RGB, khong nhiet", "2026-12-20_cnn4/predictions.csv.gz", "(no thermal, seeds 2-4)", "nguoi do (eol.csv)"),
    ("CNN+RGB+nhiet, nhan cat 96 h", "2026-12-21_cap/predictions.csv.gz", "96 h", "nguoi do (eol.csv)"),
    ("CNN+RGB+nhiet, nhan cat 72 h", "2026-12-21_cap/predictions.csv.gz", "72 h", "nguoi do (eol.csv)"),
    ("CNN+RGB+nhiet", "2026-12-21_alt_firm45/predictions.csv.gz", "thermal+time", "Shore C <= 45"),
    ("CNN+RGB, khong nhiet", "2026-12-21_alt_firm45/predictions.csv.gz", "no thermal", "Shore C <= 45"),
    ("HI: anh -> do cung -> RUL (LightGBM)", "2026-12-21_hi45/predictions.csv.gz", None, "Shore C <= 45"),
    ("CNN+RGB+nhiet", "2026-12-21_alt_firm50/predictions.csv.gz", "thermal+time", "Shore C <= 50"),
    ("Do cung DO THAT moi ngay, ngoai suy (tham chieu)", "2026-12-21_firmx45/predictions.csv.gz", None, "Shore C <= 45"),
    ("Do cung DO THAT moi ngay, ngoai suy (tham chieu)", "2026-12-21_firmx50/predictions.csv.gz", None, "Shore C <= 50"),
]


def main():
    rows = []
    for name, fp, filt, lab in RUNS:
        p = EXP / fp
        if not p.exists():
            print("chua co", fp); continue
        P = pd.read_csv(p)
        if filt:
            P = P[P["name"].str.contains(filt, regex=False)]
        if not len(P):
            print("rong", fp, filt); continue
        P = P.reset_index(drop=True)
        P["b0"] = b0(P)
        m = metrics(P); mb = metrics(P, "b0")
        rows.append(dict(model=name, labels=lab, n_event=int(P[P.event].fruit_uid.nunique()), **m,
                         **{f"b0_{k}": v for k, v in mb.items()}))
    R = pd.DataFrame(rows)
    out = EXP / "2026-12-21_xai" / "round4_metrics.csv"
    R.to_csv(out, index=False)
    with pd.option_context("display.width", 250):
        print(R.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
