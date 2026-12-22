import numpy as np, pandas as pd, cv2, pytest
from pathlib import Path
from fruit_rul.config import load_config, deep_merge
from fruit_rul.preprocess import segmentation as seg, identity, color, crop
from fruit_rul.features import image_features as imf, env_features as envf
from fruit_rul.labels.eol import attach_rul
from fruit_rul.data.split import group_kfold, assert_no_leak

ROOT = Path(__file__).resolve().parents[1]
LAYOUT = {"rows": 2, "cols": 3, "ids": [["M1", "M2", "M3"], ["M4", "M5", "M6"]]}


def synth_tray(shift=(0, 0), tint=(1.0, 1.0, 1.0)):
    img = np.full((540, 960, 3), (235, 235, 235), np.uint8)
    img[:, :120] = (190, 190, 190)  # thanh hop xam
    k = 0
    for r, cy in enumerate((150, 390)):
        for c, cx in enumerate((300, 520, 740)):
            col = (60, 170, 120) if k != 4 else (40, 190, 200)  # M5 vang hon
            cv2.ellipse(img, (cx + shift[0], cy + shift[1]), (90, 60), 30, 0, 360, col, -1)
            k += 1
    return np.clip(img * np.array(tint)[None, None, :], 0, 255).astype(np.uint8)


@pytest.fixture
def cfg():
    c = load_config(ROOT, "20261208_181219_MANGO_01")
    c["rgb"]["work_scale"] = 1.0
    return c


def test_config_layers(cfg):
    assert cfg["fruit"] == "mango" and cfg["expected_per_tray"] == 6
    assert cfg["layout"]["ids"][1][1] == "M5"
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_segmentation_and_ids(cfg):
    img = synth_tray()
    m, info = seg.foreground_mask(img, cfg)
    objs = identity.assign_grid_ids(seg.instances(m, cfg, 6), LAYOUT)
    assert len(objs) == 6
    ids = {o["fruit_id"]: o["centroid"] for o in objs}
    assert ids["M1"][0] < ids["M2"][0] < ids["M3"][0]
    assert ids["M1"][1] < ids["M4"][1]


def test_white_paper_correction_removes_tint(cfg):
    img = synth_tray(tint=(0.9, 1.0, 1.08))
    m, _ = seg.foreground_mask(img, cfg)
    out, info = color.correct(img, m, cfg)
    paper = out[20:60, 400:600].reshape(-1, 3).mean(0)
    assert np.ptp(paper) < 4, paper


def test_yellow_fruit_has_lower_hue(cfg):
    img = synth_tray()
    m, _ = seg.foreground_mask(img, cfg)
    objs = {o["fruit_id"]: o for o in identity.assign_grid_ids(seg.instances(m, cfg, 6), LAYOUT)}
    h5 = imf.color_features(img, objs["M5"]["mask"], cfg)["hue_lab_mean"]
    h1 = imf.color_features(img, objs["M1"]["mask"], cfg)["hue_lab_mean"]
    assert h5 < h1


def test_crop_shape(cfg):
    img = synth_tray(); m, _ = seg.foreground_mask(img, cfg)
    o = seg.instances(m, cfg, 6)[0]
    c, cm = crop.crop_fruit(img, o["mask"], 128)
    assert c.shape == (128, 128, 3) and cm.any()


def test_handling_event_detection():
    rows = []
    for t in range(6):
        for i, fid in enumerate(["M1", "M2"]):
            dx = 80 if t >= 3 else 0
            rows.append({"index": t, "fruit_id": fid, "cx": 100 + 300 * i + dx + 0.5 * t, "cy": 100})
    df = identity.handling_events(pd.DataFrame(rows), 25)
    assert df.groupby("index")["handled"].first().tolist() == [False, False, False, True, False, False]
    assert df.groupby("index")["segment_id"].first().tolist() == [0, 0, 0, 1, 1, 1]


def test_rul_with_censoring():
    t0 = pd.Timestamp("2026-12-08T18:00+07:00")
    feats = pd.DataFrame({"session_id": "S", "fruit_id": ["A", "A", "B", "B"],
                          "time": [t0, t0 + pd.Timedelta("24h")] * 2})
    eol = pd.DataFrame({"session_id": ["S"], "fruit_id": ["A"], "eol_time": [t0 + pd.Timedelta("48h")]})
    d = attach_rul(feats, eol, session_end=t0 + pd.Timedelta("72h"))
    a = d[d.fruit_id == "A"]; b = d[d.fruit_id == "B"]
    assert a["rul"].tolist() == [48.0, 24.0] and a["event_observed"].all()
    assert b["rul"].isna().all() and b["rul_lower_bound"].tolist() == [72.0, 48.0]


def test_split_has_no_fruit_leak():
    df = pd.DataFrame({"session_id": "S", "fruit_id": np.repeat([f"M{i}" for i in range(1, 7)], 10)})
    for tr, va in group_kfold(df, 3):
        assert_no_leak(df, tr, va)


def test_env_cleaning():
    t = pd.date_range("2026-12-08 18:00", periods=60, freq="10s", tz="Asia/Ho_Chi_Minh")
    e = pd.DataFrame({"time": t, "temperature_c": 25.0, "humidity_pct": 70.0})
    e.loc[5, "temperature_c"] = 999  # gia tri loi
    r = envf.clean_env(e, "1min")
    assert r["temperature_c"].between(24, 26).all()
    assert (r["vpd_kpa"] > 0).all()


def test_spot_count_and_glcm_entropy(cfg):
    img = synth_tray(); m, _ = seg.foreground_mask(img, cfg)
    objs = {o["fruit_id"]: o for o in identity.assign_grid_ids(seg.instances(m, cfg, 6), LAYOUT)}
    clean = imf.color_features(img, objs["M1"]["mask"], cfg)
    cx, cy = map(int, objs["M1"]["centroid"])
    spotted = img.copy()
    for dx in (-30, 0, 30):
        cv2.circle(spotted, (cx + dx, cy), 6, (20, 60, 40), -1)
    sp = imf.color_features(spotted, objs["M1"]["mask"], cfg)
    assert clean["spot_count"] == 0 and sp["spot_count"] == 3 and sp["spot_density_per_10kpx"] > 0
    c, cm = crop.crop_fruit(spotted, objs["M1"]["mask"], 128)
    c0, cm0 = crop.crop_fruit(img, objs["M1"]["mask"], 128)
    assert imf.texture_features(c, cm)["glcm_entropy"] > imf.texture_features(c0, cm0)["glcm_entropy"]


def test_mean_kinetic_temperature():
    const = envf.mean_kinetic_temperature(pd.Series([25.0] * 10), 83.144)
    assert np.allclose(const, 25.0)
    var = envf.mean_kinetic_temperature(pd.Series([20.0, 30.0]), 83.144)
    assert var.iloc[-1] > 25.0  # MKT nghieng ve nhiet do cao (Arrhenius)


def test_rul_piecewise_cap():
    t = pd.date_range("2026-12-08", periods=5, freq="24h", tz="Asia/Ho_Chi_Minh")
    f = pd.DataFrame({"session_id": "S", "fruit_id": "M1", "time": t})
    eol = pd.DataFrame({"session_id": ["S"], "fruit_id": ["M1"], "eol_time": [t[-1]]})
    d = attach_rul(f, eol, t[-1], rul_cap=48)
    assert d["rul"].tolist() == [96, 72, 48, 24, 0] and d["rul_pw"].tolist() == [48, 48, 48, 24, 0]


def test_standardize_uses_train_stats_only():
    from fruit_rul.data.split import standardize_by_fold
    df = pd.DataFrame({"x": [0.0, 2.0, 100.0]})
    out = standardize_by_fold(df, ["x"], [0, 1])
    assert out["x"].tolist() == [-1.0, 1.0, 99.0]


def test_censor_time_extends_lower_bound():
    t0 = pd.Timestamp("2026-12-08 12:00", tz="Asia/Ho_Chi_Minh")
    feats = pd.DataFrame({"session_id": "S", "fruit_id": ["A", "B"], "time": [t0, t0]})
    eol = pd.DataFrame({"session_id": ["S", "S"], "fruit_id": ["A", "B"], "eol_time": [pd.NaT, pd.NaT],
                        "censor_time": [t0 + pd.Timedelta("100h"), None]})
    d = attach_rul(feats, eol, session_end=t0 + pd.Timedelta("72h"))
    assert d["rul_lower_bound"].tolist() == [100.0, 72.0] and not d["event_observed"].any()
    assert "censor_time" not in d.columns
