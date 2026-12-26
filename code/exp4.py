"""Exp 4: do common clean-up steps or other model types remove the effect? Meaningless labels, unseen lab."""
import sys, json, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn; from lib import *; from scipy.ndimage import gaussian_filter, median_filter
torch.set_num_threads(1); M = MASK
def su(p): return p / p.sum((1, 2), keepdims=True) * M.sum()
def clip(p):
    v = p[:, M]; a, b = np.percentile(v, [1, 99], axis=1); return np.clip((p - a[:, None, None]) / np.maximum(b - a, 1)[:, None, None], 0, 1) * M
def z(p): v = p[:, M]; return (p - v.mean(1)[:, None, None]) / v.std(1)[:, None, None] * M
def logmm(p): q = np.log1p(p); return q / q.max((1, 2), keepdims=True)
NORM = {"raw counts": lambda p: p, "divide by total": su, "divide by maximum": lambda p: p / p.max((1, 2), keepdims=True), "z-score": z, "log, scaled to max": logmm, "square root of share": lambda p: np.sqrt(su(p)),
        "clip 1-99 % to 0-1": clip, "median filter 3x3": lambda p: su(np.stack([median_filter(q, 3) for q in p]) * M + 1e-6), "Gaussian blur (2 px)": lambda p: su(np.stack([gaussian_filter(q, 2) for q in p]) * M), "bin 4x4": lambda p: su(np.kron(p.reshape(-1, 12, 4, 12, 4).sum((2, 4)), np.ones((1, 4, 4))) * M)}
def fe(p):
    f = [p[:, B == i].mean(1) for i in range(12)] + [p[:, B == i].std(1) for i in range(2, 12)]
    for lo, hi in ((.1, .45), (.45, .8)):
        m = (RR > lo) & (RR < hi); f += [np.abs((p[:, m] * np.exp(1j * k * TH[m])).mean(1)) for k in range(1, 9)]
    return np.stack(f, 1)
B = np.clip((RR / .9 * 12).astype(int), 0, 12)
class CNN:
    def fit(s, X, y):
        torch.manual_seed(0); s.m, s.d = float(X.mean()), float(X.std()) + 1e-9; X = torch.tensor(((X - s.m) / s.d).astype(np.float32))[:, None]; y = torch.tensor(y)
        c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        s.n = nn.Sequential(*c(1, 12), *c(12, 24), *c(24, 48), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 2)); T = 6 * len(X) // 64
        o = torch.optim.AdamW(s.n.parameters(), 2e-3, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, 5e-3, total_steps=T)
        for _ in range(T): i = torch.randint(len(X), (64,)); o.zero_grad(); Fn.cross_entropy(s.n(X[i]), y[i]).backward(); o.step(); sc.step()
        s.n.eval(); return s
    @torch.no_grad()
    def predict(s, X): return s.n(torch.tensor(((X - s.m) / s.d).astype(np.float32))[:, None]).argmax(1).numpy()
class RF:
    def fit(s, X, y): from sklearn.ensemble import RandomForestClassifier; s.M = RandomForestClassifier(200, random_state=0, n_jobs=1).fit(X, y); return s
    def predict(s, X): return s.M.predict(X)
def main(kind):
    n = 160; r0 = draw; P = {(d, h): draw(d, N, n, seed=sd) for d in ROBUST for h, N, sd in ((0, 1000, 0), (1, 2000, 0), ("eq", 1000, 1))}; out = []
    cs = [c for c in itertools.combinations(range(8), 4) if 0 in c]; cs = cs if kind != "cnn" else cs[::6] if len(sys.argv) < 3 else cs[::9]; only = sys.argv[2:]
    for nm, f in NORM.items():
        if only and nm not in only: continue
        G = {k: f(p) for k, p in P.items()}; G = G if kind == "cnn" else {k: fe(p) for k, p in G.items()}; Mo = dict(lr=LR, rf=RF, cnn=CNN)[kind]
        for mode in (("tied",) if kind == "cnn" and nm not in ("raw counts", "divide by total") else ("tied", "equal")):
            A = []; W = []
            for c in (cs if kind == "lr" else cs[::5] if kind == "rf" else cs):
                lab = {d: int(i in c) for i, d in enumerate(ROBUST)}; g = lambda d, h: G[d, (h if mode == "tied" else ("eq" if h else 0))]
                for t in ROBUST:
                    tr = [d for d in ROBUST if GROUP[d] != GROUP[t]]
                    if len({lab[d] for d in tr}) < 2: continue
                    w = Mo().fit(np.concatenate([g(d, lab[d]) for d in tr]), np.repeat([lab[d] for d in tr], n)); A.append((w.predict(g(t, lab[t])) == lab[t]).mean())
                    if mode == "tied": W.append((w.predict(g(t, 1 - lab[t])) == lab[t]).mean())
            out.append(dict(model=kind, norm=nm, mode=mode, acc=[float(a) for a in A], swapped=[float(a) for a in W])); print(f"{kind:4s}{nm:24s}{mode:6s} unseen lab {np.mean(A):.3f}" + (f"  swapped {np.mean(W):.3f}" if W else ""), flush=True); json.dump(out, open(f"results/exp4_{kind}{chr(95)+chr(98) if only else str()}.json", "w"))
if __name__ == "__main__" and len(sys.argv) > 1: main(sys.argv[1])
