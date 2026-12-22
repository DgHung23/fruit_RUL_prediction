"""Mo hinh mang no-ron (PyTorch, CPU) co xu ly kiem duyet cho benchmark RUL.

Dau ra chung: RUL_hat = S * softplus((Tbar - t)/S + o(x)), voi Tbar = tuoi tho trung binh cac qua co su kien
trong tap train va S = 100 gio. Khi o(x) = 0 mo hinh trung voi baseline "tuoi tho trung binh - t"; mang chi hoc
phan hieu chinh tu du lieu ("baseline-anchored"). Ham mat mat:
  qua co su kien : Huber((RUL_hat - y)/S)
  qua kiem duyet : max(0, y_lb - RUL_hat)^2 / S^2   (chi phat khi du doan nho hon can duoi)
Moi qua co trong so bang nhau (trong so mau = 1 / so frame cua qua). Ensemble 3 seed.

Kien truc:
  mlp  : early fusion (noi tat ca dac trung) -> MLP 64-32
  gmu  : intermediate fusion, Gated Multimodal Unit (Arevalo et al. 2017): moi phuong thuc -> h_m = tanh(W_m x_m),
         trong so z = softmax(V [x_1..x_M]) theo frame, h = sum z_m h_m, dau ra tu [h, t]
  gru  : chuoi 24 gio (48 buoc 30 phut) dac trung da noi -> GRU 32 -> dau ra
  tcn  : chuoi 24 gio -> TCN nhan qua (dilation 1,2,4,8, kernel 3) -> dau ra
"""
from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

S = 100.0
torch.set_num_threads(2)


class MLP(nn.Module):
    def __init__(self, p, h=64, drop=0.1):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(p, h), nn.GELU(), nn.Dropout(drop), nn.Linear(h, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x, t):
        return self.f(x).squeeze(-1)


class GMU(nn.Module):
    def __init__(self, slices, h=16, drop=0.1):
        super().__init__()
        self.slices = slices
        self.enc = nn.ModuleList([nn.Linear(b - a, h) for a, b in slices])
        p = sum(b - a for a, b in slices)
        self.gate = nn.Linear(p, len(slices))
        self.drop = nn.Dropout(drop)
        self.head = nn.Sequential(nn.Linear(h + 1, 16), nn.GELU(), nn.Linear(16, 1))
        self.last_gate = None

    def forward(self, x, t):
        hs = torch.stack([torch.tanh(e(x[:, a:b])) for e, (a, b) in zip(self.enc, self.slices)], 1)  # n, M, h
        xs = torch.cat([x[:, a:b] for a, b in self.slices], 1)
        z = torch.softmax(self.gate(xs), -1)
        self.last_gate = z.detach()
        hfu = self.drop((z.unsqueeze(-1) * hs).sum(1))
        return self.head(torch.cat([hfu, (t / S).unsqueeze(-1)], 1)).squeeze(-1)


class GRUNet(nn.Module):
    def __init__(self, p, h=32):
        super().__init__()
        self.g = nn.GRU(p, h, batch_first=True)
        self.o = nn.Linear(h, 1)

    def forward(self, x, t):
        y, _ = self.g(x)
        return self.o(y[:, -1]).squeeze(-1)


class TCN(nn.Module):
    def __init__(self, p, h=32, k=3, dil=(1, 2, 4, 8), drop=0.1):
        super().__init__()
        self.convs = nn.ModuleList()
        c = p
        for d in dil:
            self.convs.append(nn.Conv1d(c, h, k, dilation=d))
            c = h
        self.pads = [(k - 1) * d for d in dil]
        self.drop = nn.Dropout(drop)
        self.o = nn.Linear(h, 1)

    def forward(self, x, t):
        z = x.transpose(1, 2)
        for i, (cv, pd_) in enumerate(zip(self.convs, self.pads)):
            y = F.gelu(cv(F.pad(z, (pd_, 0))))
            z = y + z if (i > 0) else y
            z = self.drop(z)
        return self.o(z[:, :, -1]).squeeze(-1)


class TorchRUL:
    uses_censored = True

    def __init__(self, arch="mlp", slices=None, epochs=400, lr=3e-3, wd=1e-3, seeds=(0, 1, 2), cens_w=1.0, use_cens=True):
        self.arch, self.slices, self.epochs, self.lr, self.wd = arch, slices, epochs, lr, wd
        self.seeds, self.cens_w, self.use_cens = seeds, cens_w, use_cens

    def _net(self, p):
        if self.arch == "mlp":
            return MLP(p)
        if self.arch == "gmu":
            return GMU(self.slices)
        if self.arch == "gru":
            return GRUNet(p)
        if self.arch == "tcn":
            return TCN(p)
        raise ValueError(self.arch)

    def _out(self, net, X, t):
        o = net(X, t)
        return S * F.softplus((self.Tbar - t) / S + o)

    def fit(self, X, tr):
        ev = tr["event"].to_numpy(bool)
        self.Tbar = float(tr[ev].groupby("fruit_uid")["life_h"].first().mean())
        keep = np.ones(len(tr), bool) if self.use_cens else ev
        X = torch.tensor(np.asarray(X)[keep], dtype=torch.float32)
        t = torch.tensor(tr["t_h"].to_numpy(float)[keep], dtype=torch.float32)
        y = torch.tensor(np.nan_to_num(tr["y"].to_numpy(float))[keep], dtype=torch.float32)
        lb = torch.tensor(tr["y_lb"].to_numpy(float)[keep], dtype=torch.float32)
        e = torch.tensor(ev[keep])
        cnt = tr["fruit_uid"].map(tr["fruit_uid"].value_counts()).to_numpy(float)[keep]
        w = torch.tensor(1.0 / cnt, dtype=torch.float32)
        self.nets = []
        for sd in self.seeds:
            torch.manual_seed(sd); np.random.seed(sd)
            net = self._net(X.shape[-1])
            opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.wd)
            for ep in range(self.epochs):
                net.train(); opt.zero_grad()
                r = self._out(net, X, t)
                le = F.huber_loss(r[e] / S, y[e] / S, reduction="none", delta=0.5)
                loss = (w[e] * le).sum() / w[e].sum()
                if (~e).any():
                    lc = F.relu(lb[~e] - r[~e]) / S
                    loss = loss + self.cens_w * (w[~e] * lc ** 2).sum() / w[e].sum()
                loss.backward(); opt.step()
            net.eval(); self.nets.append(net)
        return self

    @torch.no_grad()
    def predict(self, X, te):
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        t = torch.tensor(te["t_h"].to_numpy(float), dtype=torch.float32)
        ps, gates = [], []
        for n in self.nets:
            ps.append(self._out(n, X, t).numpy())
            if self.arch == "gmu":
                gates.append(n.last_gate.numpy())
        self.gates = np.mean(gates, 0) if gates else None
        return np.mean(ps, 0)


def make_windows(df, X, L=48):
    """Cua so qua khu L buoc (theo thu tu thoi gian trong luoi) cho moi dong; dem dau bang dong dau tien cua qua."""
    X = np.asarray(X, np.float32)
    out = np.empty((len(df), L, X.shape[1]), np.float32)
    for uid, idx in df.groupby("fruit_uid", sort=False).indices.items():
        idx = idx[np.argsort(df["t_h"].to_numpy()[idx])]
        Xi = X[idx]
        pad = np.concatenate([np.repeat(Xi[:1], L - 1, 0), Xi], 0)
        for j, row in enumerate(idx):
            out[row] = pad[j:j + L]
    return out
