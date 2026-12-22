"""Vong 6: dung lai pipeline cua bai bo (Nam et al.) tren xoai va so sanh cong bang.

  RUL_LABELS=data/labels/eol_v2_rot3mm_proposed.csv python scripts/run_avo.py --hourly experiments/2026-12-22_hourly \
      --out experiments/2026-12-22_avo_v2 --configs early-mamba,early-gru,...

Theo bai bo: moi gio 1 token = [ResNet18 ImageNet dong bang 512 chieu (chuan hoa theo fold), Linear+ReLU(so lieu so)->64];
so lieu so = nhiet do, do am moi truong, do cung lan do gan nhat (giu tu lan do); KHONG dua thoi gian da troi qua vao.
Cua so L = 96 gio, buoc 1 gio, nhan = RUL cua frame cuoi (sau EOL = 0, giu toi 24 h sau EOL).
Encoder GRU hoac Mamba (selective SSM, viet bang PyTorch thuan); fusion early / late / bottleneck (MBT).
Huber (delta = 1 h), AdamW, ReduceLROnPlateau, dung som theo MAE cua 1 qua validation trong tap train.
LOFO 6 qua. Qua bi kiem duyet: hinge max(0, can duoi - du doan) khi huan luyen, khong cham diem.

regime avo  : chi cua so co du 96 h lich su (nhu bai bo)
regime full : cua so dau doi duoc dem bang token dau tien (de cham ca vong doi theo protocol cua minh)
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); warnings.filterwarnings("ignore")
from fruit_rul.benchmark.altlabels import relabel
torch.set_num_threads(int(os.environ.get("TT", 2)))
L = 96
POST_EOL_H = 24
PATIENCE = int(os.environ.get("PATIENCE", 10))


# ------------------------------------------------------------------ encoders
class MambaBlock(nn.Module):
    """Mamba-1 selective SSM (Gu & Dao 2023), quet tuan tu bang PyTorch thuan."""
    def __init__(self, d, d_state=8, expand=2, k=4):
        super().__init__()
        di = expand * d; self.di, self.ds = di, d_state
        self.norm = nn.LayerNorm(d)
        self.inp = nn.Linear(d, 2 * di)
        self.conv = nn.Conv1d(di, di, k, groups=di, padding=k - 1)
        self.dt_rank = max(1, d // 16)
        self.xproj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)
        self.dtproj = nn.Linear(self.dt_rank, di)
        A = torch.arange(1, d_state + 1).float().repeat(di, 1)
        self.A_log = nn.Parameter(torch.log(A)); self.D = nn.Parameter(torch.ones(di))
        self.out = nn.Linear(di, d)

    def forward(self, x):                      # x: B x T x d
        B, T, _ = x.shape
        u, z = self.inp(self.norm(x)).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dbc = self.xproj(u); dt, Bm, Cm = dbc.split([self.dt_rank, self.ds, self.ds], -1)
        dt = F.softplus(self.dtproj(dt))                                   # B T di
        A = -torch.exp(self.A_log)                                         # di ds
        la = (dt.unsqueeze(-1) * A).clamp(min=-10.0)                       # log he so suy giam moi buoc, B T di ds
        dBu = dt.unsqueeze(-1) * Bm.unsqueeze(2) * u.unsqueeze(-1)         # B T di ds
        # quet song song theo khoi 8 buoc (float64): h_t = e^{c_t} (h0 + sum_{s<=t} e^{-c_s} dBu_s), c = cumsum(la)
        h = x.new_zeros(B, self.di, self.ds, dtype=torch.float64); ys = []
        for s0 in range(0, T, 8):
            c = torch.cumsum(la[:, s0:s0 + 8].double(), 1)
            hs = torch.exp(c) * (h.unsqueeze(1) + torch.cumsum(torch.exp(-c) * dBu[:, s0:s0 + 8].double(), 1))
            ys.append((hs * Cm[:, s0:s0 + 8].unsqueeze(2).double()).sum(-1))
            h = hs[:, -1]
        y = torch.cat(ys, 1).to(x.dtype) + u * self.D
        return x + self.out(y * F.silu(z))


class Enc(nn.Module):
    def __init__(self, din, kind, d=64, layers=2):
        super().__init__()
        self.kind = kind; self.proj = nn.Linear(din, d)
        if kind == "gru":
            self.rnn = nn.GRU(d, d, batch_first=True)
        else:
            self.blocks = nn.ModuleList([MambaBlock(d) for _ in range(layers)]); self.nf = nn.LayerNorm(d)

    def forward(self, x, seq=False):
        h = self.proj(x)
        if self.kind == "gru":
            o, _ = self.rnn(h)
        else:
            for b in self.blocks:
                h = b(h)
            o = self.nf(h)
        return o if seq else o[:, -1]


class Model(nn.Module):
    def __init__(self, fusion, kind, d_img, d_num, d=64):
        super().__init__()
        self.fusion = fusion
        self.num = nn.Sequential(nn.Linear(d_num, 64), nn.ReLU()) if d_num else None
        if fusion == "early":
            self.enc = Enc(d_img + (64 if d_num else 0), kind, d); self.head = nn.Linear(d, 1)
        elif fusion == "image":
            self.enc = Enc(d_img, kind, d); self.head = nn.Linear(d, 1)
        elif fusion == "numeric":
            self.enc = Enc(64, kind, d); self.head = nn.Linear(d, 1)
        elif fusion == "late":
            self.ei, self.en = Enc(d_img, kind, d), Enc(64, kind, d); self.head = nn.Linear(2 * d, 1)
        elif fusion == "mbt":
            self.ei, self.en = Enc(d_img, kind, d), Enc(64, kind, d)
            self.tok = nn.Parameter(torch.randn(4, d) * 0.02)
            self.a1 = nn.MultiheadAttention(d, 4, batch_first=True); self.a2 = nn.MultiheadAttention(d, 4, batch_first=True)
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); self.head = nn.Linear(d, 1)

    def forward(self, img, num):
        n = self.num(num) if self.num is not None else None
        if self.fusion == "early":
            o = self.enc(torch.cat([img, n], -1) if n is not None else img)
        elif self.fusion == "image":
            o = self.enc(img)
        elif self.fusion == "numeric":
            o = self.enc(n)
        elif self.fusion == "late":
            o = torch.cat([self.ei(img), self.en(n)], -1)
        else:
            si, sn = self.ei(img, seq=True), self.en(n, seq=True)
            q = self.tok.unsqueeze(0).expand(img.shape[0], -1, -1)
            q = self.ln1(q + self.a1(q, si, si)[0]); q = self.ln2(q + self.a2(q, sn, sn)[0]); o = q.mean(1)
        return F.relu(self.head(o).squeeze(-1))


# ------------------------------------------------------------------ data
def load(hourly_dir, labels):
    H = pd.read_csv(Path(hourly_dir) / "hourly.csv")
    E = np.load(Path(hourly_dir) / "emb.npy"); EF = np.load(Path(hourly_dir) / "emb_flip.npy")
    R = relabel(H, pd.read_csv(labels))
    H["event"] = R["event_observed"].to_numpy(bool); H["rul"] = R["rul"].to_numpy(); H["lb"] = R["rul_lower_bound"].to_numpy()
    H["firm"] = H.groupby("fruit_uid")["firm_mean_last"].transform(lambda s: s.ffill().bfill())
    for c in ("env_temperature_c", "env_humidity_pct"):
        H[c] = H.groupby("fruit_uid")[c].transform(lambda s: s.interpolate().ffill().bfill())
    return H, E, EF


def windows(H, regime):
    """chi so cua so: (fruit, end row index, array of L row indices)."""
    out = []
    for uid, g in H.groupby("fruit_uid", sort=True):
        g = g.sort_values("hour"); idx = g.index.to_numpy()
        ev = bool(g.event.iloc[0]); rul = g.rul.to_numpy(float); lb = g.lb.to_numpy(float)
        for k in range(len(idx)):
            if ev and rul[k] < -POST_EOL_H: break
            if (not ev) and lb[k] < 0: break
            if regime == "avo" and k < L - 1: continue
            w = idx[max(0, k - L + 1):k + 1]
            if len(w) < L: w = np.concatenate([np.repeat(w[:1], L - len(w)), w])
            out.append((uid, idx[k], w))
    return out


def tensors(H, E, W, cols_num, mu_i, sd_i, mu_n, sd_n, emb=None):
    emb = E if emb is None else emb
    I = np.stack([(emb[w] - mu_i) / sd_i for _, _, w in W]).astype(np.float32)
    if cols_num:
        A = (H[cols_num].to_numpy(float) - mu_n) / sd_n
        N = np.stack([A[w] for _, _, w in W]).astype(np.float32)
    else:
        N = np.zeros((len(W), L, 0), np.float32)
    end = [e for _, e, _ in W]
    ev = H.loc[end, "event"].to_numpy(bool)
    y = np.where(ev, np.maximum(H.loc[end, "rul"].to_numpy(float), 0), H.loc[end, "lb"].to_numpy(float))
    return torch.tensor(I), torch.tensor(N), torch.tensor(y, dtype=torch.float32), torch.tensor(ev)


def train_eval(cfg, H, E, EF, tr_f, va_f, te_f, regime, cols_num, seeds, max_ep=60):
    W = windows(H, regime)
    Wtr = [w for w in W if w[0] in tr_f]; Wva = [w for w in W if w[0] == va_f]; Wte = [w for w in W if w[0] == te_f]
    rows_tr = np.unique(np.concatenate([w for _, _, w in Wtr]))
    mu_i, sd_i = E[rows_tr].mean(0), E[rows_tr].std(0) + 1e-6
    if cols_num:
        Xn = H.loc[rows_tr, cols_num].to_numpy(float); mu_n, sd_n = Xn.mean(0), Xn.std(0) + 1e-6
    else:
        mu_n = sd_n = None
    Itr, Ntr, ytr, etr = tensors(H, E, Wtr, cols_num, mu_i, sd_i, mu_n, sd_n)
    Itf, _, _, _ = tensors(H, E, Wtr, cols_num, mu_i, sd_i, mu_n, sd_n, emb=EF)
    Iva, Nva, yva, eva = tensors(H, E, Wva, cols_num, mu_i, sd_i, mu_n, sd_n)
    Ite, Nte, yte, ete = tensors(H, E, Wte, cols_num, mu_i, sd_i, mu_n, sd_n)
    fusion, kind = cfg
    preds = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = Model(fusion, kind, E.shape[1], len(cols_num))
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=4)
        best, best_state, bad = 1e9, None, 0
        for ep in range(max_ep):
            m.train(); perm = torch.randperm(len(ytr))
            for k in range(0, len(perm), 64):
                b = perm[k:k + 64]
                flip = torch.rand(len(b)) < 0.5
                I = torch.where(flip.view(-1, 1, 1), Itf[b], Itr[b])
                p = m(I, Ntr[b]); e = etr[b]
                loss = torch.zeros(())
                if e.any(): loss = loss + F.huber_loss(p[e], ytr[b][e], delta=1.0)
                if (~e).any(): loss = loss + F.relu(ytr[b][~e] - p[~e]).mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                pv = m(Iva, Nva)
                mae = (pv[eva] - yva[eva]).abs().mean().item() if eva.any() else F.relu(yva - pv).mean().item()
            sch.step(mae)
            if mae < best - 1e-3: best, best_state, bad = mae, {k: v.clone() for k, v in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= PATIENCE: break
        m.load_state_dict(best_state); m.eval()
        with torch.no_grad():
            preds.append(torch.cat([m(Ite[k:k + 256], Nte[k:k + 256]) for k in range(0, len(yte), 256)]).numpy())
    end = [e for _, e, _ in Wte]
    o = H.loc[end, ["fruit_uid", "hour", "event", "rul", "lb"]].copy(); o["pred"] = np.mean(preds, 0)
    return o


def classical(name, H, tr_f, te_f, regime, cols_num):
    from sklearn.linear_model import RidgeCV
    import lightgbm as lgb
    W = windows(H, regime)
    end_tr = [e for f, e, _ in W if f in tr_f and H.loc[e, "event"]]; end_te = [e for f, e, _ in W if f == te_f]
    ytr = np.maximum(H.loc[end_tr, "rul"].to_numpy(float), 0)
    o = H.loc[end_te, ["fruit_uid", "hour", "event", "rul", "lb"]].copy()
    if name == "mean":
        o["pred"] = ytr.mean(); return o
    if name == "b0":
        lives = H[H.fruit_uid.isin(tr_f) & H.event].groupby("fruit_uid").apply(lambda g: (g.hour + g.rul).iloc[0])
        o["pred"] = np.maximum(lives.mean() - o.hour, 0); return o
    Xtr = H.loc[end_tr, cols_num].to_numpy(float); Xte = H.loc[end_te, cols_num].to_numpy(float)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    if name == "ridge":
        r = RidgeCV(alphas=np.logspace(-3, 3, 20)).fit((Xtr - mu) / sd, ytr); o["pred"] = np.maximum(r.predict((Xte - mu) / sd), 0)
    else:
        r = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=20, n_jobs=1, verbose=-1).fit(Xtr, ytr)
        o["pred"] = np.maximum(r.predict(Xte), 0)
    return o


def score(P, H):
    """tra ve dict chi so theo 3 tap cham."""
    life = H[H.event].groupby("fruit_uid").apply(lambda g: (g.hour + g.rul).iloc[0])
    out = {}
    E = P[P.event].copy(); E["y"] = np.maximum(E.rul, 0)
    sets = {"avo_preEOL": (E.hour >= L) & (E.rul >= 0), "avo_inclpost24": (E.hour >= L), "full_preEOL": E.rul >= 0}
    for nm, m in sets.items():
        S = E[m]
        per = S.groupby("fruit_uid").apply(lambda x: pd.Series(dict(mae=np.mean(np.abs(x.pred - x.y)), rmse=np.sqrt(np.mean((x.pred - x.y) ** 2)), n=len(x))))
        out[f"{nm}_mae"] = per.mae.mean(); out[f"{nm}_mae_sd"] = per.mae.std(); out[f"{nm}_rmse"] = per.rmse.mean()
        out[f"{nm}_n"] = int(per.n.sum()); out[f"{nm}_fruits"] = len(per)
        for f, r in per.iterrows(): out[f"{nm}_rmse_{f[-2:]}"] = r.rmse
    C = P[~P.event]
    out["cens_lb_ok"] = float((C.pred >= C.lb).mean()) if len(C) else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hourly", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="mean,b0,ridge,lgbm,early-mamba,early-gru,late-mamba,late-gru,mbt-gru,image-gru,image-mamba")
    ap.add_argument("--max-ep", type=int, default=60); ap.add_argument("--regime", default="avo"); ap.add_argument("--firm", default="1"); ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    labels = os.environ["RUL_LABELS"]
    H, E, EF = load(a.hourly, labels)
    cols_num = ["env_temperature_c", "env_humidity_pct"] + (["firm"] if a.firm == "1" else [])
    fruits = sorted(H.fruit_uid.unique()); ev_f = sorted(H[H.event].fruit_uid.unique())
    seeds = [int(s) for s in a.seeds.split(",")]
    rows, allp = [], []
    for c in a.configs.split(","):
        t1 = time.time(); P = []
        for te in fruits:
            tr = [f for f in fruits if f != te]
            cand = [f for f in ev_f if f != te]
            va = cand[(fruits.index(te)) % len(cand)]
            if c in ("mean", "b0", "ridge", "lgbm"):
                P.append(classical(c, H, tr, te, a.regime, cols_num))
            else:
                fu, kind = c.split("-")
                P.append(train_eval((fu, kind), H, E, EF, [f for f in tr if f != va], va, te, a.regime, cols_num, seeds, max_ep=a.max_ep))
        P = pd.concat(P); P["config"] = c; allp.append(P)
        s = score(P, H); s.update(config=c, regime=a.regime, firm=a.firm, labels=Path(labels).stem, sec=round(time.time() - t1))
        rows.append(s)
        print(f"{c:<13} avo MAE {s['avo_preEOL_mae']:6.2f} RMSE {s['avo_preEOL_rmse']:6.2f} | +post {s['avo_inclpost24_mae']:6.2f} | full RMSE {s['full_preEOL_rmse']:6.2f}  ({s['sec']}s)", flush=True)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
        pd.concat(allp).to_csv(out / "predictions.csv.gz", index=False)
    json.dump(dict(vars(a), labels=labels, L=L, post_eol_h=POST_EOL_H, cols_num=cols_num), open(out / "config.json", "w"), indent=1)


if __name__ == "__main__":
    main()
