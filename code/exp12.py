"""Exp 12: real low-dose Au and Gd2O3 scans from a lab not used in training. Usage: [ON=1] exp12.py <hub data dir>; ON=1 uses positions on the specimen only (exp 12d, reported)"""
import sys, os, json, itertools, numpy as np, torch; hub = sys.argv[1]
from lib import *; from cache import read, disk; import polar; torch.set_num_threads(2); n = 200
def specimen(fn):                    # positions on the specimen: signal outside the beam disk, smoothed, above Otsu's threshold
    from scipy.ndimage import gaussian_filter; z = np.load("results/images.npz"); g = gaussian_filter(z[("Gd2O3" if "Gd2O3" in fn else "Au") + "|outer"], 4); h, e = np.histogram(g, 256); c = (e[1:] + e[:-1]) / 2; w = np.cumsum(h); m = np.cumsum(h * c); T = w[-1]; v = (m[-1] * w / T - m) ** 2 / np.maximum(w * (T - w), 1); return g > c[v.argmax()]
def read_on(fn, m, k, r):            # k neighbouring frames, all on the specimen
    import h5py; M = specimen(fn); w = int(np.ceil(np.sqrt(k))); I = np.pad(np.cumsum(np.cumsum(M, 0), 1), ((1, 0), (1, 0))); ok = (I[w:, w:] - I[:-w, w:] - I[w:, :-w] + I[:-w, :-w]) == w * w; ys, xs = np.nonzero(ok); j = r.choice(len(ys), m, replace=len(ys) < m); q = np.arange(w * w)[:k]; Y, X = ys[j][:, None] + q // w, xs[j][:, None] + q % w
    with h5py.File(f"{hub}/{fn}.h5") as f:
        d = f["data"]; P = np.zeros((m, *d.shape[2:]), np.float32)
        for a in np.unique(Y): g, b = np.nonzero(Y == a); np.add.at(P, g, d[a].astype(np.float32)[X[g, b]])
    return P, None
if os.environ.get("ON"): [print(fn, f"on specimen: {specimen(fn).mean():.2f} of the scan") for fn in ("You2025_Au_lowdose", "You2025_Gd2O3")]
def frames(fn, k, seed=0):
    p = f"{hub}/{fn}.h5"; m = np.mean(read(p, 1500, 16, 1, np.random.default_rng(7))[0], 0); c = disk(m); P = (read_on(fn, n + 60, k, np.random.default_rng([seed, k])) if os.environ.get("ON") else read(p, n + 60, k, 1, np.random.default_rng([seed, k])))[0].astype(np.int64)
    q = P.shape[1]; Y, X = np.mgrid[:q, :q]; inn = np.hypot(Y - c[0], X - c[1]) < HALF * c[2]; V, Yi, Xi = P[:, inn], Y[inn], X[inn]; T = V.sum(1); V = V[T > .5 * np.median(T)][:n]; assert len(V) == n
    ex = np.sqrt(FOOT ** 2 - 1 / 12 / c[2] ** 2); out = []; r = np.random.default_rng([seed, k, 1])
    for v in V:                    # same blur and random size, position and rotation as every other scan; every count kept
        h = np.repeat(np.arange(len(v)), v); m_ = len(h); y = (Yi[h] + r.uniform(-.5, .5, m_) - c[0]) / c[2] + r.normal(0, ex, m_); x = (Xi[h] + r.uniform(-.5, .5, m_) - c[1]) / c[2] + r.normal(0, ex, m_)
        t = r.uniform(0, 2 * np.pi); s = 1 + r.uniform(-JR, JR); d = r.uniform(-JC, JC, 2); y, x = y * np.cos(t) - x * np.sin(t), y * np.sin(t) + x * np.cos(t); out.append(np.histogram2d(y * s + d[0], x * s + d[1], S, [[-HALF, HALF]] * 2)[0] * MASK)
    return np.array(out, np.float32), float(np.median(V.sum(1)))
def cut(p, N, r=np.random.default_rng(3)):
    v = p.reshape(len(p), -1).astype(np.int64); return np.stack([r.multivariate_hypergeometric(a, min(int(N), a.sum()), method="marginals") for a in v]).reshape(p.shape).astype(np.float32)
KS = {"Au": ("You2025_Au_lowdose", (1, 2, 3, 4, 6, 9, 16)), "Gd2O3": ("You2025_Gd2O3", (1, 2, 4, 6, 9, 16, 36, 100, 169))}; PT, EL = {}, {}
for nm, (fn, ks) in KS.items():
    for k in ks: PT[nm, str(k)], EL[nm, str(k)] = frames(fn, k); print(f"{nm} {k:3d} frames: median {EL[nm, str(k)]:.0f} counts in the beam disk", flush=True)
    k = str(ks[-1]); PT[nm, "cut"] = cut(PT[nm, k], np.median(PT[nm, "1"].sum((1, 2)))); EL[nm, "cut"] = float(np.median(PT[nm, "cut"].sum((1, 2))))
FE = {k: feats(v) for k, v in PT.items()}; PO = {k: polar.norm(v) for k, v in PT.items()}; cs = [c for c in itertools.combinations(range(8), 4) if 0 in c]; R = dict(counts={"|".join(k): v for k, v in EL.items()}, a=[], b=[])
show = lambda tag, rows: [print(f"{tag} {nm}: " + "  ".join(f"{k}f/{EL[nm, k]:.0f}: {np.mean([q['share'][f'{nm}|{k}'] for q in rows]):.2f} ({min(q['share'][f'{nm}|{k}'] for q in rows):.2f}-{max(q['share'][f'{nm}|{k}'] for q in rows):.2f})" for a, k in PT if a == nm), flush=True) for nm in KS if f"{nm}|1" in rows[0]["share"]]
for nm, lv in (("Gd2O3", (1000, 2000)), ("Au", (4000, 8000))):
    P = {(d, h): draw(d, lv[h], 160, seed=h) for d in ROBUST for h in (0, 1)}; F = {k: feats(v) for k, v in P.items()}; Q = {k: polar.norm(v) for k, v in P.items()}
    for kind in ("logistic", "network"):
        rows = []
        for flip in (0, 1):
            for ci, c in enumerate(cs if kind == "logistic" else cs[::9]):
                hi = [int(i in c) ^ flip for i in range(8)]; l = [int(i in c) for i in range(8)]; hc = 1 ^ flip
                if kind == "logistic": w = LR().fit(np.concatenate([F[d, hi[i]] for i, d in enumerate(ROBUST)]), np.repeat(l, 160)); f = lambda k: w.predict(FE[k])
                else: M = polar.fit([(np.concatenate([Q[d, hi[i]] for i, d in enumerate(ROBUST) if l[i] == z]), z) for z in (0, 1)], ci, 25); f = lambda k: M(torch.tensor(PO[k])).argmax(1).detach().numpy()
                rows.append(dict(model=kind, split=c, flip=flip, share={"|".join(k): float((f(k) == hc).mean()) for k in PT if k[0] == nm}))
        R["a"] += rows; show(f"12a {kind}, trained at {lv}, called high-dose class |", rows)
from sklearn.linear_model import LogisticRegression
FR = ["MOSS-6", "Zr-BTB", "MIL-101", "UiO-66", "Zeolite-Beta", "Apoferritin"]; D = ROBUST + FR; rec = json.load(open("results/exp5_7.json"))["recorded"]; y = np.repeat([int(d in FR) for d in D], 160)
for sd in (0, 1, 2):
    N_ = {d: draw(d, rec[d], 160, seed=100 * sd) for d in D}
    if sd == 0:
        X = np.concatenate([feats(N_[d]) for d in D]); m, s = X.mean(0), X.std(0) + 1e-9; w = LogisticRegression(max_iter=3000, class_weight="balanced").fit((X - m) / s, y); R["b"].append(dict(model="logistic", seed=0, share={"|".join(k): float((w.predict((FE[k] - m) / s) == 1).mean()) for k in PT}))
    fr = np.concatenate([polar.norm(N_[d]) for d in FR]); ro = np.concatenate([polar.norm(N_[d]) for d in ROBUST]); r = np.random.default_rng(sd); fr = np.concatenate([fr, fr[r.choice(len(fr), len(ro) - len(fr), replace=False)]])
    M = polar.fit([(ro, 0), (fr, 1)], sd, 25); R["b"].append(dict(model="network", seed=sd, share={"|".join(k): float((M(torch.tensor(PO[k])).argmax(1) == 1).float().mean()) for k in PT}))
for kind in ("logistic", "network"): show(f"12b {kind}, called beam-sensitive |", [q for q in R["b"] if q["model"] == kind])
json.dump(R, open("results/exp12" + ("_on" if os.environ.get("ON") else "") + ".json", "w"), indent=1)
