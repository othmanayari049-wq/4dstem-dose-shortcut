"""Exp 8: real 1 ms and 10 ms recordings of silicon at two beam angles (KP et al. 2025). Usage: exp8.py <hub data dir> <logistic|network> <seeds> <tag>"""
import sys, json, numpy as np, h5py, hdf5plugin, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1); SRC = sys.argv[1]; WHICH, SEEDS, TAG = sys.argv[2], [int(q) for q in sys.argv[3].split(",")], sys.argv[4]    # model, seeds, output tag
W = 44; rng0 = np.random.default_rng(1); ADU = 578.
yy, xx = np.mgrid[-W:W, -W:W] + .5; RR = np.hypot(yy, xx); B = (RR / W * 14).astype(int)
def load(k):                       # electrons (ADU / 578, rounded), window centred on the direct beam
    with h5py.File(f"{SRC}/KP2025_cepstral_SiGe_{k}.h5") as f: P = np.stack([f["data"][y][:, :126] for y in range(128)]).astype(np.float32)
    m = P.mean((0, 1)); t = m > .5 * m.max(); Y, X = np.mgrid[:126, :128]; cy, cx = int(round((Y * m * t).sum() / (m * t).sum())), int(round((X * m * t).sum() / (m * t).sum()))
    P = P[:, :, cy - W:cy + W, cx - W:cx + W]; assert P.shape[2:] == (2 * W, 2 * W), (cy, cx, P.shape)
    P = np.clip(np.rint(P / ADU), 0, None); print(f"{k}: centre {cy},{cx}; electrons in window {P.sum((2, 3)).mean():.0f}; outer pixels {P[:, :, RR > .95 * W].mean():.2f} electrons", flush=True)
    T = P.sum((2, 3)); bad = (T < .5 * np.median(T)) | (T > 2 * np.median(T)); print(f"  broken frames (total below half or above twice the median): {bad.sum()} of {bad.size}, rows {np.unique(np.nonzero(bad)[0])[:12]}", flush=True)
    for y, x in zip(*np.nonzero(bad)):                     # replaced by the nearest good frame in the same scan
        d = np.where(bad, 1e9, np.hypot(*(np.mgrid[:128, :128] - np.array([y, x])[:, None, None]))); P[y, x] = P[np.unravel_index(d.argmin(), d.shape)]
    return P
K = {(a, t): load(f"{a}_{t}ms") for a in ("a1p6", "a3") for t in (1, 10)}
def su(p): return p / p.sum((1, 2), keepdims=True) * p[0].size
def feats(p):
    q = su(p).reshape(len(p), -1); b = B.ravel(); o = [q[:, b == i].mean(1) for i in range(14)]; o2 = [q[:, b == i].std(1) / (q[:, b == i].mean(1) + 1e-3) for i in range(14)]
    d = np.abs(np.diff(su(p), axis=2)); r = B[:, 1:]; o3 = [d[:, r == i].mean(1) / (q[:, b == i].mean(1) + 1e-3) for i in range(14)]; return np.stack(o + o2 + o3, 1)
class Simple:
    def __init__(s, X, y, seed):
        from sklearn.linear_model import LogisticRegression
        f = feats(X); s.m, s.d = f.mean(0), f.std(0) + 1e-9; s.M = LogisticRegression(max_iter=5000).fit((f - s.m) / s.d, y)
    def __call__(s, X): return s.M.predict((feats(X) - s.m) / s.d)
class Net:                          # small image network on square-root-scaled share of electrons, random mirror flips and rotations by 90 degrees
    def __init__(s, X, y, seed):
        torch.manual_seed(seed); X = torch.tensor(s.pre(X)); y = torch.tensor(y); c = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        s.n = nn.Sequential(*c(1, 16), *c(16, 32), *c(32, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2)); T = 8 * len(X) // 64
        o = torch.optim.AdamW(s.n.parameters(), 2e-3, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, 5e-3, total_steps=T)
        for _ in range(T):
            i = torch.randint(len(X), (64,)); b = torch.rot90(X[i], int(torch.randint(4, (1,))), (2, 3)); b = b.flip(3) if torch.rand(1) < .5 else b
            o.zero_grad(); F.cross_entropy(s.n(b), y[i]).backward(); o.step(); sc.step()
        s.n.eval()
    def pre(s, p): return np.sqrt(su(p)).astype(np.float32)[:, None]
    @torch.no_grad()
    def __call__(s, X): return torch.cat([s.n(torch.tensor(s.pre(q))) for q in np.array_split(X, max(1, len(X) // 256))]).argmax(1).numpy()
def area(a, t, half, axis, n, seed):    # positions from one half of the scan, 8-position gap between halves
    r = np.random.default_rng([seed, half, axis]); u = r.integers(0, 60, n) + 68 * half; v = r.integers(0, 128, n); i, j = (u, v) if axis == 0 else (v, u); return K[a, t][i, j]
R = {"8a": [], "8b": []}; n = 500
for mname, M in [q for q in (("logistic", Simple), ("network", Net)) if q[0] == WHICH]:
    for seed in SEEDS:
        for A, Z in (("a1p6", "a3"), ("a3", "a1p6")):
            for axis in (0, 1):
                te = {(h, t): area(Z, t, h, axis, n, 50 + seed) for h in (0, 1) for t in (1, 10)}
                for tie in ((1, 10), (10, 1)):
                    w = M(np.concatenate([area(A, tie[h], h, axis, n, seed) for h in (0, 1)]), np.repeat([0, 1], n), seed); pr = {k: float((w(x) == k[0]).mean()) for k, x in te.items()}
                    R["8a"].append(dict(model=mname, seed=seed, train=A, test=Z, axis=axis, tie=tie, usual=(pr[0, tie[0]] + pr[1, tie[1]]) / 2, swapped=(pr[0, tie[1]] + pr[1, tie[0]]) / 2))
                    json.dump(R, open(f"results/exp8_{TAG}.json", "w"), indent=1); print(R["8a"][-1], flush=True)
                for t in (1, 10):    # equal exposure: is there any real signal in the label?
                    w = M(np.concatenate([area(A, t, h, axis, n, seed) for h in (0, 1)]), np.repeat([0, 1], n), seed); R["8a"].append(dict(model=mname, seed=seed, train=A, test=Z, axis=axis, equal_ms=t, equal=float(np.mean([(w(te[h, t]) == h).mean() for h in (0, 1)]))))
            r = np.random.default_rng(seed); q = lambda: (r.integers(0, 128, 2 * n), r.integers(0, 128, 2 * n)); w = M(np.concatenate([K[A, 1][q()], K[A, 10][q()]]), np.repeat([0, 1], 2 * n), seed)
            i, j = r.integers(1, 126, n), r.integers(1, 125, n); add = sum(K[Z, 1][i + a, j + b] for a in (-1, 0, 1) for b in (-1, 0, 1)) + K[Z, 1][i, j + 2]; thin = r.binomial(K[Z, 10][i, j].astype(np.int64), .1).astype(np.float32); half = r.binomial(K[Z, 10][i, j].astype(np.int64), .5).astype(np.float32)
            R["8b"].append(dict(model=mname, seed=seed, train=A, test=Z, **{k: float(w(x).mean()) for k, x in {"real 1 ms": K[Z, 1][i, j], "real 10 ms": K[Z, 10][i, j], "10 ms, 90% removed": thin, "ten 1 ms frames added": add}.items()}))
    S = [q for q in R["8a"] if q["model"] == mname]; g = lambda k, f=lambda q: True: [q[k] for q in S if k in q and f(q)]
    print(f"\n{mname}: label tied to exposure -> other beam angle: usual {np.mean(g('usual')):.3f} (min {min(g('usual')):.3f}), swapped {np.mean(g('swapped')):.3f} (max {max(g('swapped')):.3f}); equal exposure {np.mean(g('equal')):.3f} (range {min(g('equal')):.2f}-{max(g('equal')):.2f})")
    for q in [q for q in R["8b"] if q["model"] == mname]: print("  8b called '10 ms':", q, flush=True)
json.dump(R, open(f"results/exp8_{TAG}.json", "w"), indent=1)
