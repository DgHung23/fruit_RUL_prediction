"""Vong 6 (theo bai bo): bang theo gio cho moi qua + embedding ResNet18 ImageNet dong bang.

  python scripts/build_hourly_resnet.py --crops <.../MANGO_01> --weights <resnet18-f37072fd.pth> --out experiments/2026-12-22_hourly

Moi gio t (tinh tu lan chup dau): frame gan nhat trong +-15 phut (bo frame qc_exclude_suggest neu con frame khac).
Luu: hourly.csv (fruit_uid, time, t_h, env T/RH, do cung lan do gan nhat, 49 dac trung RGB tuong doi cua
benchmark), emb.npy (N x 512, anh goc), emb_flip.npy (N x 512, lat ngang; chi dung lam tang cuong luc huan luyen).
Crop 256x256 nen den da xoay truc chinh (pipeline tien xu ly) -> resize 224, chuan hoa ImageNet.
"""
from __future__ import annotations
import argparse, sys, time
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
torch.set_num_threads(int(__import__("os").environ.get("TT", 4)))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--crops", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(ROOT / "data/processed/dataset.csv", low_memory=False)
    d["time"] = pd.to_datetime(d["time"], format="ISO8601", utc=True)
    t0 = d["time"].min()
    d["t_h"] = (d["time"] - t0) / pd.Timedelta("1h")
    d["bad"] = d.get("qc_exclude_suggest", 0).fillna(0).astype(int)
    rows = []
    for uid, g in d.groupby("fruit_uid"):
        g = g.sort_values("t_h")
        for h in np.arange(1, np.floor(g.t_h.max()) + 1):
            c = g[(g.t_h - h).abs() <= 0.25]
            if not len(c):
                continue
            c = c.assign(dist=(c.t_h - h).abs() + 10 * c.bad).sort_values("dist")
            r = c.iloc[0]; rows.append(dict(fruit_uid=uid, hour=h, src_index=r.name))
    H = pd.DataFrame(rows)
    keep = ["fruit_uid", "session_id", "fruit_id", "time", "t_h", "crop_path", "env_temperature_c", "env_humidity_pct",
            "firm_mean_last", "qc_exclude_suggest"]
    H = H.join(d.loc[H.src_index, keep].reset_index(drop=True).drop(columns="fruit_uid"))
    H.to_csv(out / "hourly.csv", index=False)
    print("gio:", len(H), H.groupby("fruit_uid").size().to_dict(), flush=True)
    net = torchvision.models.resnet18(); net.load_state_dict(torch.load(a.weights, map_location="cpu"))
    net.fc = torch.nn.Identity(); net.eval()
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    E, EF = [], []
    T0 = time.time()
    with torch.no_grad():
        for k in range(0, len(H), 64):
            ims = []
            for p in H.crop_path.iloc[k:k + 64]:
                im = cv2.imread(str(Path(a.crops) / p))
                im = np.zeros((256, 256, 3), np.uint8) if im is None else im
                ims.append(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA))
            x = (torch.tensor(np.stack(ims)).permute(0, 3, 1, 2).float() / 255 - mean) / std
            E.append(net(x).numpy()); EF.append(net(x.flip(-1)).numpy())
            if k % 640 == 0:
                print(k, len(H), f"{time.time() - T0:.0f}s", flush=True)
    np.save(out / "emb.npy", np.concatenate(E).astype(np.float32)); np.save(out / "emb_flip.npy", np.concatenate(EF).astype(np.float32))
    print("xong", f"{time.time() - T0:.0f}s")


if __name__ == "__main__":
    main()
