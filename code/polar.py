"""Cue-conflict test. Training pairs make material and detector labels identical; test pairs put them in conflict.
swap accuracy (scored on MATERIAL): 1 = follows material, 0 = follows acquisition source, 0.5 = neither."""
import argparse, json
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(2)
DIRS = {"A": (("STO_Merlin", "MOF_EMPAD"), ("STO_EMPAD", "MOF_Merlin")), "B": (("STO_EMPAD", "MOF_Merlin"), ("STO_Merlin", "MOF_EMPAD"))}
NR, NT, S = 12, 48, 48            # polar input: 12 rings x 48 angles; angle shifts = rotations, so invariance is built in
_y, _x = np.mgrid[:S, :S] + .5 - S / 2; _r = np.hypot(_y, _x) / (S / 2) / .9; _in = _r < 1
_bin = ((_r * NR).astype(int) * NT + ((np.arctan2(_y, _x) / 2 / np.pi % 1) * NT).astype(int))[_in]
def norm(x):                       # share of electrons per ring and angle, square-root scaled (empty inner bins stay 0)
    W = np.zeros((_in.sum(), NR * NT), np.float32); W[np.arange(len(_bin)), _bin] = 1
    p = (x[:, _in] @ W) / np.clip(x[:, _in].sum(1, keepdims=True), 1e-6, None) / np.clip(W.sum(0), 1, None) * _in.sum()
    return np.sqrt(np.clip(p, 0, None)).reshape(-1, NR, NT).astype(np.float32)
def split(z, cell, lvl):       # spatially blocked, see prepare.load
    x, pos = norm(z[f"{cell}/{lvl}"]), z[f"{cell}/split"]; return x[pos == 0], x[pos == 1], x
class Net(nn.Module):               # circular 1-D convolutions along angle, pooled by mean and variance over all angles
    def __init__(s, m, d):
        super().__init__(); s.register_buffer("m", m); s.register_buffer("d", d); c = lambda i, o, k: nn.Conv1d(i, o, k, padding=k // 2, padding_mode="circular")
        s.a, s.b = c(NR, 24, 13), c(24, 24, 7); s.na, s.nb = nn.BatchNorm1d(24), nn.BatchNorm1d(24); s.o = nn.Sequential(nn.BatchNorm1d(NR + 96), nn.Dropout(.3), nn.Linear(NR + 96, 2))
    def forward(s, x):
        ring = x.mean(2); x = (x - s.m) / s.d; h = s.na(s.a(x)); g = F.gelu(s.nb(s.b(F.gelu(h))))
        return s.o(torch.cat([ring, h.mean(2), h.var(2), g.mean(2), g.var(2)], 1))
def fit(tr, seed, epochs):          # tr: list of (patterns, label); classes are balanced; random rotations (angle shifts) and mirror flips
    torch.manual_seed(seed); r = np.random.default_rng(seed); m = min(len(x) for x, _ in tr)
    X = torch.tensor(np.concatenate([x[r.permutation(len(x))[:m]] for x, _ in tr])); Y = torch.tensor(np.repeat([y for _, y in tr], m))
    M = Net(X.mean((0, 2))[None, :, None], X.std((0, 2))[None, :, None] + 1e-6); steps = epochs * (len(X) // 64)
    o = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sch = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, total_steps=steps)
    for t in range(steps):
        i = torch.randint(len(X), (64,)); b = torch.roll(X[i], int(torch.randint(NT, (1,))), 2); b = b.flip(2) if torch.rand(1) < .5 else b
        o.zero_grad(); F.cross_entropy(M(b), Y[i]).backward(); o.step(); sch.step()
    return M.eval()
@torch.no_grad()
def acc(M, x, y): return float((M(torch.tensor(x)).argmax(1) == y).float().mean())
def main(a):
    z = np.load(a.npz); res = []
    for lvl in a.levels.split(","):
        D = {c: split(z, c, lvl) for c in ("STO_Merlin", "STO_EMPAD", "MOF_EMPAD", "MOF_Merlin")}
        for d, (tr, te) in DIRS.items():
            for s in range(a.seeds):
                M = fit([(D[tr[0]][0], 0), (D[tr[1]][0], 1)], s, a.epochs)
                per = [acc(M, D[te[0]][2], 0), acc(M, D[te[1]][2], 1)]
                res.append(dict(level=lvl, direction=d, seed=s, same_source=np.mean([acc(M, D[tr[0]][1], 0), acc(M, D[tr[1]][1], 1)]), swap=np.mean(per), swap_STO=per[0], swap_MOF=per[1]))
        for s in range(a.seeds):   # reference: both sources of each material in training (spatially held-out test)
            M = fit([(np.concatenate([D["STO_Merlin"][0], D["STO_EMPAD"][0]]), 0), (np.concatenate([D["MOF_EMPAD"][0], D["MOF_Merlin"][0]]), 1)], s, a.epochs)
            res.append(dict(level=lvl, direction="mixed", seed=s, same_source=np.mean([acc(M, D[c][1], y) for c, y in (("STO_Merlin", 0), ("STO_EMPAD", 0), ("MOF_EMPAD", 1), ("MOF_Merlin", 1))])))
        for d in ("A", "B", "mixed"):
            R = [r for r in res if r["level"] == lvl and r["direction"] == d]; g = lambda k: f"{np.mean([r[k] for r in R]):.3f}+-{np.std([r[k] for r in R]):.3f}"
            print(f"{lvl:8s} {d:5s} same-source {g('same_source')}" + ("" if d == "mixed" else f"  swap {g('swap')}  (STO {g('swap_STO')}, MOF {g('swap_MOF')})"), flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)
if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("npz"); p.add_argument("--out", default="results.json")
    p.add_argument("--seeds", type=int, default=5); p.add_argument("--levels", default="native,aligned,dose,psf"); p.add_argument("--epochs", type=int, default=25); main(p.parse_args())
