import numpy as np, pandas as pd, pytest
from pathlib import Path
from fruit_rul.config import load_config
from fruit_rul.measurements import firmness as fm

ROOT = Path(__file__).resolve().parents[1]
SESSION = "20261208_181219_MANGO_01"
RAW = ROOT / "data/raw/mango/firmness/firmness_sheet_2026-12-08_to_11_v2.csv"
FC = {"sides": ["front", "back"], "regions": ["stem", "body", "tip"], "value_range": [0, 100]}
TZ = "Asia/Ho_Chi_Minh"


def synth_raw(tmp_path, slope=-2.0):
    rows = []
    for k, fid in enumerate(["F01", "F02"]):
        for d, (date, t) in enumerate([("2026-01-01", ""), ("2026-01-02", "09:00"), ("2026-01-03", "09:00")]):
            for side in FC["sides"]:
                for r, reg in enumerate(FC["regions"]):
                    v = 80 + r + (slope * d if k == 0 else 0)
                    rows.append(["S1", fid, date, t, "", side, reg, v, int(fid == "F02" and d == 2 and reg == "tip")])
    p = tmp_path / "f.csv"
    pd.DataFrame(rows, columns=fm.RAW_COLS).to_csv(p, index=False)
    return p


def test_load_validate_and_map(tmp_path):
    df = fm.load_raw(synth_raw(tmp_path))
    assert fm.validate(df, FC) == []
    df = fm.assign_fruit_ids(df, {"F01": "M1", "F02": "M2"})
    assert set(df["fruit_id"]) == {"M1", "M2"}
    with pytest.raises(ValueError):
        fm.assign_fruit_ids(df, {"F01": "M1"})


def test_validate_catches_problems(tmp_path):
    df = fm.load_raw(synth_raw(tmp_path))
    bad = df.copy(); bad.loc[0, "side"] = "top"; bad.loc[1, "value"] = 150
    bad = pd.concat([bad, bad.iloc[[5]]])
    msgs = " | ".join(fm.validate(bad, FC))
    assert "side" in msgs and "ngoai khoang" in msgs and "trung khoa" in msgs


def test_missing_time_imputed_or_dropped(tmp_path):
    df = fm.load_raw(synth_raw(tmp_path))
    ss = pd.Timestamp("2026-01-01 18:15", tz=TZ)
    a = fm.resolve_times(df, "session_start", ss)
    assert a.loc[a["date"] == "2026-01-01", "time"].eq(ss).all()
    assert a["time_imputed"].sum() == 12 and str(a["time"].dt.tz) == TZ
    b = fm.resolve_times(df, "drop")
    assert len(b) == len(df) - 12
    with pytest.raises(ValueError):
        fm.resolve_times(df, "session_start", None)


def test_aggregate_and_trends(tmp_path):
    df = fm.resolve_times(fm.assign_fruit_ids(fm.load_raw(synth_raw(tmp_path)), None), "session_start",
                          pd.Timestamp("2026-01-01 08:00", tz=TZ))
    agg = fm.aggregate(df)
    assert len(agg) == 6 and (agg["firm_n"] == 6).all()
    f1 = agg[agg["fruit_id"] == "F01"].sort_values("time")
    assert f1["firm_mean"].tolist() == pytest.approx([81, 79, 77])
    assert f1["firm_reg_tip"].iloc[0] == 82 and f1["firm_side_front"].iloc[0] == 81
    assert f1["firm_mean_rel"].iloc[0] == 1.0
    assert agg.loc[agg["fruit_id"] == "F02", "firm_n_uncertain"].sum() == 2
    tr = fm.trends(df, ("fruit_id",)).set_index("fruit_id")
    assert tr.loc["F01", "first"] == 81 and tr.loc["F01", "last"] == 77   # dung trung binh, khong lay 1 o
    assert tr.loc["F01", "slope_per_day"] < -1.5 and abs(tr.loc["F02", "slope_per_day"]) < 1e-9
    assert tr.loc["F02", "n_values"] == 18 and tr.loc["F02", "n_uncertain"] == 2


def test_attach_frames_nearest_and_gap():
    man = pd.DataFrame({"index": [1, 2, 3], "time": pd.to_datetime(["2026-01-02 08:55", "2026-01-02 09:00", "2026-01-02 09:05"]).tz_localize(TZ),
                        "env_temperature_c": [20.0, 21.0, 22.0]})
    meas = pd.DataFrame({"fruit_id": ["M1", "M1"], "time": pd.to_datetime(["2026-01-02 09:01", "2026-01-02 12:00"]).tz_localize(TZ)})
    j = fm.attach_frames(meas, man, max_gap_min=10).sort_values("time")
    assert j["frame_index"].iloc[0] == 2 and j["env_temperature_c"].iloc[0] == 21.0
    assert np.isnan(j["frame_index"].iloc[1])   # cach > 10 phut -> khong ghep


def test_handling_context():
    t = pd.to_datetime(["2026-01-02 06:00", "2026-01-02 09:00", "2026-01-02 12:00"]).tz_localize(TZ)
    feats = pd.DataFrame({"index": [1, 2, 3], "time": t, "handled": [False, True, False], "fruit_id": "M1"})
    w = fm.handling_windows(feats)
    meas = pd.DataFrame({"time": pd.to_datetime(["2026-01-02 08:15", "2026-01-02 10:00"]).tz_localize(TZ)})
    assert fm.handling_context(meas, w)["in_handling_window"].tolist() == ["1->2", ""]


def test_last_before_never_uses_future():
    t = pd.date_range("2026-01-01 00:00", periods=5, freq="6h", tz=TZ)
    frames = pd.DataFrame({"session_id": "S1", "fruit_id": "M1", "time": t})
    meas = pd.DataFrame({"session_id": "S1", "fruit_id": "M1", "time": [t[1] + pd.Timedelta("1h")],
                         "firm_mean": [70.0], "firm_side_front": [69.0], "firm_min": [65.0]})
    out = fm.last_before(frames, meas)
    assert out["firm_mean_last"].isna().tolist() == [True, True, False, False, False]
    assert out["firm_last_h_ago"].iloc[2] == pytest.approx(5.0)


def test_grid_mapping_check_finds_identity():
    grid_s, grid_i = [["F01", "F02", "F03"], ["F04", "F05", "F06"]], [["M1", "M2", "M3"], ["M4", "M5", "M6"]]
    rates = {"1": -1.0, "2": -0.2, "3": -0.5, "4": 0.5, "5": -3.0, "6": 0.1}
    t = pd.date_range("2026-01-01 09:00", periods=4, freq="1D", tz=TZ)
    long = pd.DataFrame([{"sheet_fruit_id": f"F0{k}", "time": tt, "side": "front", "value": 80 + 2 * r * d}
                         for k, r in rates.items() for d, tt in enumerate(t)])
    tf = pd.date_range(t[0], t[-1], freq="3h")
    feats = pd.DataFrame([{"fruit_id": f"M{k}", "time": tt, "hue_lab_mean": 110 + r * (i * 3 / 24)}
                          for k, r in rates.items() for i, tt in enumerate(tf)])
    chk = fm.grid_mapping_check(long, feats, grid_s, grid_i)
    assert chk.iloc[0]["transform"] == "identity" and chk.iloc[0]["spearman"] == pytest.approx(1.0)


@pytest.mark.skipif(not RAW.exists(), reason="chua co file do cung that")
def test_real_sheet_is_complete_and_valid():
    cfg = load_config(ROOT, SESSION)
    df = fm.load_raw(cfg["firmness"]["files"], ROOT)
    assert fm.validate(df, cfg["firmness"]) == []
    assert len(df) == 6 * 12 * 6                      # 6 qua x 12 lan do (08-19/12) x (2 mat x 3 vung)
    assert df.groupby(["sheet_fruit_id", "date"]).size().eq(6).all()
    assert set(cfg["firmness"]["id_map"]) == set(df["sheet_fruit_id"])
    first = df[df["date"] <= "2026-12-11"]
    assert first["value"].between(50, 90).all() and df["value"].between(0, 100).all()
    assert not first["uncertain"].any()               # 8 o dot 1 da duoc nguoi do xac nhan (14/12)
    assert not df["uncertain"].any()                  # moi o da duoc nguoi do xac nhan (20/12)
    f02 = df[(df.sheet_fruit_id == "F02") & (df.date == "2026-12-12") & (df.side == "back") & (df.region == "body")]
    assert f02["value"].tolist() == [74]
    v1 = fm.load_raw(RAW.with_name("firmness_sheet_2026-12-08_to_11.csv"))
    assert (v1["value"].to_numpy() == first["value"].to_numpy()).all()   # xac nhan khong doi gia tri


def test_impute_times_for_one_date():
    df = pd.DataFrame({"date": ["2026-12-13", "2026-12-14", "2026-12-08"], "time": ["", "14:15", ""], "time_end": ["", "", ""]})
    out = fm.resolve_times(df, "session_start", "2026-12-08 18:15", impute_times={"2026-12-13": "12:00"})
    assert out["time"].dt.strftime("%m-%d %H:%M").tolist() == ["12-13 12:00", "12-14 14:15", "12-08 18:15"]
    assert out["time_imputed"].tolist() == [True, False, True]
