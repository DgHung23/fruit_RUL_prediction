"""Gop dac trung moi phien + nhan EOL -> bang huan luyen co RUL va fold chia theo qua.
Neu phien co firmness_by_measurement.csv, them firm_*_last + firm_last_h_ago (lan do cung gan nhat truoc frame).

Chay sau run_preprocess.py. Khi data/labels/eol.csv con trong, RUL = NaN va moi mau
duoc coi la bi kiem duyet (event_observed=False) -> chi dung de kham pha / tu giam sat.
  python scripts/build_dataset.py
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from fruit_rul.config import load_config
from fruit_rul.labels.eol import load_eol, attach_rul
from fruit_rul.data.split import group_kfold, leave_session_out, fruit_uid
from fruit_rul.measurements.firmness import last_before

cfg = load_config(ROOT)
reg = pd.read_csv(ROOT / cfg["paths"]["sessions_registry"])
eol = load_eol(ROOT / cfg["paths"]["labels"])
parts = []
for _, s in reg.iterrows():
    f = ROOT / cfg["paths"]["processed"] / s["fruit"] / s["session_id"] / "features.csv"
    if not f.exists():
        print("bo qua (chua tien xu ly):", s["session_id"]); continue
    d = pd.read_csv(f); d["time"] = pd.to_datetime(d["time"], format="ISO8601")
    man = pd.read_csv(ROOT / s["raw_dir"] / "manifest.csv")
    end = pd.to_datetime(man["timestamp"], format="ISO8601").max()
    d = attach_rul(d, eol, end, unit="h", rul_cap=cfg["labels"].get("rul_cap_h"))
    fp = f.parent / "firmness_by_measurement.csv"   # do scripts/process_firmness.py tao
    if fp.exists():
        fmeas = pd.read_csv(fp); fmeas["time"] = pd.to_datetime(fmeas["time"], format="ISO8601")
        d = last_before(d, fmeas)   # lan do cung gan nhat TRUOC frame (khong nhin tuong lai)
    hq = ROOT / cfg["paths"]["interim"] / s["fruit"] / s["session_id"] / "handling_qc.csv"   # do scripts/qc_handling.py tao
    if hq.exists():
        q = pd.read_csv(hq, usecols=["index", "qc_handling", "transient_frac"])
        d = d.merge(q, on="index", how="left")
        # goi y loai khi huan luyen: frame co tac dong (qua bi xe dich/xoay hoac anh co vat la thoang qua).
        # Frame cham mep (border) van giu: dien tich chi giam ~1%, dac trung mau van dung.
        d["qc_exclude_suggest"] = d["qc_handling"].isin(["moved", "transient"]).astype(int)
    parts.append(d)
df = pd.concat(parts, ignore_index=True)
df["fruit_uid"] = fruit_uid(df)
df["fold"] = -1
splitter = leave_session_out(df) if df["session_id"].nunique() >= 3 else group_kfold(df, cfg["split"]["n_splits"], cfg["split"]["seed"])
for k, (_, va) in enumerate(splitter):
    df.loc[df.index[va], "fold"] = k
out = ROOT / cfg["paths"]["processed"] / "dataset.csv"
df.to_csv(out, index=False)
print(f"{len(df)} mau, {df['fruit_uid'].nunique()} qua, {df['event_observed'].sum()} mau co nhan EOL -> {out}")
print(df.groupby("fold")["fruit_uid"].unique())
