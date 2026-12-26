"""Exp 9: real electron counts made by adding recorded frames (nothing removed). Usage: exp9.py <hub data dir> <pilot data dir>"""
import sys, json, itertools, numpy as np, torch; from lib import *; import lib; from cache import D as DS, read, disk; import polar
torch.set_num_threads(1); hub, pilot = sys.argv[1:3]; n = 200
def frames(name, k, seed=0):       # k neighbouring recorded frames added; every electron inside the beam disk kept
    _, _, _, _, sc, _, files = DS[name]; fn = files[0]; p = os.path.join(hub, fn + ".h5"); p = p if os.path.exists(p) else os.path.join(pilot, fn + ".h5")
    r = np.random.default_rng([seed, k]); full, _ = read(p, 400, 16, sc, np.random.default_rng(7)); m = np.clip(full, 0, None).mean(0); b = 1
    while disk(m)[2] / b > 45: b *= 2
    f = lambda P: P if b == 1 else P[:, :P.shape[1] // b * b, :P.shape[1] // b * b].reshape(len(P), P.shape[1] // b, b, P.shape[1] // b, b).sum((2, 4))
    c = disk(f(np.clip(full, 0, None)).mean(0)); P = np.clip(np.rint(f(read(p, n, k, sc, r)[0])), 0, None).astype(np.int64); q = P.shape[1]; Y, X = np.mgrid[:q, :q]; inn = np.hypot(Y - c[0], X - c[1]) < HALF * c[2]
    V, Yi, Xi = P[:, inn], Y[inn], X[inn]; ex = np.sqrt(FOOT ** 2 - 1 / 12 / c[2] ** 2); out = []; r = np.random.default_rng([seed, k, 1])
    for v in V:
        h = np.repeat(np.arange(len(v)), v); m_ = len(h); y = (Yi[h] + r.uniform(-.5, .5, m_) - c[0]) / c[2] + r.normal(0, ex, m_); x = (Xi[h] + r.uniform(-.5, .5, m_) - c[1]) / c[2] + r.normal(0, ex, m_)
        t = r.uniform(0, 2 * np.pi); s = 1 + r.uniform(-JR, JR); d = r.uniform(-JC, JC, 2); y, x = y * np.cos(t) - x * np.sin(t), y * np.sin(t) + x * np.cos(t); out.append(np.histogram2d(y * s + d[0], x * s + d[1], S, [[-HALF, HALF]] * 2)[0] * MASK)
    o = np.array(out, np.float32); return o, float(np.median(V.sum(1)))
T = {}
for nm in ("MIL-101", "UiO-66"):
    for k in (1, 2, 3, 4, 6, 9, 16): o, e = frames(nm, k); T[nm, k] = (feats(o), polar.norm(o), e); print(f"{nm} {k:2d} frames added: median {e:.0f} electrons in the beam disk", flush=True)
P = {(d, h): draw(d, (1000, 2000)[h], 160, seed=h) for d in ROBUST for h in (0, 1)}; F = {k: feats(v) for k, v in P.items()}; Q = {k: polar.norm(v) for k, v in P.items()}
cs = [c for c in itertools.combinations(range(8), 4) if 0 in c]; R = []
for kind in ("logistic", "network"):
    for flip in (0, 1):            # both label assignments, so "high-dose class" is not always the same label number
        for ci, c in enumerate(cs if kind == "logistic" else cs[::9]):
            hi = [int(i in c) ^ flip for i in range(8)]; y = np.repeat([int(i in c) for i in range(8)], 160)
            if kind == "logistic": w = LR().fit(np.concatenate([F[d, hi[i]] for i, d in enumerate(ROBUST)]), y); pr = {k: float((w.predict(v[0]) == 1 ^ flip).mean()) for k, v in T.items()}
            else:
                M = polar.fit([(np.concatenate([Q[d, hi[i]] for i, d in enumerate(ROBUST) if int(i in c) == l]), l) for l in (0, 1)], ci, 25); pr = {k: float((M(torch.tensor(v[1])).argmax(1).numpy() == 1 ^ flip).mean()) for k, v in T.items()}
            R.append(dict(model=kind, split=c, flip=flip, high={f"{a}|{b}": v for (a, b), v in pr.items()}))
    for nm in ("MIL-101", "UiO-66"):
        print(kind, nm, "share called the high-dose class:", "  ".join(f"{T[nm, k][2]:.0f}e {np.mean([r['high'][f'{nm}|{k}'] for r in R if r['model'] == kind]):.2f} ({min(r['high'][f'{nm}|{k}'] for r in R if r['model'] == kind):.2f}-{max(r['high'][f'{nm}|{k}'] for r in R if r['model'] == kind):.2f})" for k in (1, 2, 3, 4, 6, 9, 16)), flush=True)
json.dump(dict(electrons={f"{a}|{b}": v[2] for (a, b), v in T.items()}, runs=R), open("results/exp9.json", "w"), indent=1)
