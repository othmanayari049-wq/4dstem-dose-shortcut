"""Independent re-check of experiments 1-3. Shares no code with lib.py/geometry.py: reads the original files, thins every raw pixel with a
binomial draw, uses no re-gridding, blur, jitter or rotation, and only ONE number per pattern: how noisy neighbouring pixels are after dividing by the total."""
import sys, itertools, numpy as np, h5py, hdf5plugin
F = {"STO-Merlin": ("Strauch2021_STO", 1, "a"), "STO-EMPAD": ("Sadri2024_STO_highmag_hd", 1, "b"), "NaNbO3": ("Harikrishnan2025_NNO_fig_4b", 1, "c"), "La3Ni2O7": ("Dong2024_La3Ni2O7_region01", 1, "k3"),
     "Si": ("Kang2025_polySi", 1, "k3"), "Diamond": ("Chen2025_NVdiamond_fig_3", 1, "k3"), "PdH": ("Shi2025_PdH_non_superlattice_500k", 1 / 3262, "c"), "SrYbF5": ("Ribet2024_UCNP_pristine", 1, "e")}
import os; rng = np.random.default_rng(12345); n = 200; T = 1000; V = {}
for d, (fn, g, grp) in F.items():
    p = f"{sys.argv[1] if len(sys.argv) > 1 else 'data'}/{fn}.h5"
    with h5py.File(p, "r") as f:
        D = f["data"]; X = np.concatenate([D[r][rng.choice(D.shape[1], 25, replace=False)] for r in np.linspace(3, D.shape[0] - 4, 8).astype(int)]).astype(float) * g
    X = np.rint(np.clip(X, 0, None)); m = X.mean(0); on = m > .5 * np.median(m[m > .5 * np.percentile(m, 98)]); iy, ix = np.nonzero(on); cy, cx = iy.mean(), ix.mean(); R = np.sqrt(on.sum() / np.pi)
    h = .6 * R; G = 16; e = lambda c: np.floor((np.arange(X.shape[1]) - c + h) / (2 * h) * G).astype(int); by, bx = e(cy), e(cx); W = lambda b: ((b[:, None] == np.arange(G)) * 1.); X = np.einsum("nyx,yi,xj->nij", X, W(by), W(bx)); area = np.outer(W(by).sum(0), W(bx).sum(0))
    V[d] = (X, area, grp)
def noise(d, N, seed):
    X, area, _ = V[d]; r = np.random.default_rng([seed, N]); tot = X.sum((1, 2)); k = tot > N; P = r.binomial(X[k].astype(int), (N / tot[k])[:, None, None]); P = P / P.sum((1, 2), keepdims=True) / area * area.sum()
    return np.log(((P[:, :, 1:] - P[:, :, :-1]) ** 2).mean((1, 2)) + ((P[:, 1:] - P[:, :-1]) ** 2).mean((1, 2)))
names = list(F)
for ratio in (1, 1.2, 1.5, 2, 5):
    Q = {(d, h): noise(d, int(T * (ratio if h else 1)), 10 + h) for d in names for h in (0, 1)}; A, S = [], []
    for c in itertools.combinations(range(8), 4):
        if 0 not in c: continue
        lab = {d: int(i in c) for i, d in enumerate(names)}
        for t in names:
            tr = [d for d in names if V[d][2] != V[t][2]]
            if len({lab[d] for d in tr}) < 2: continue
            mu = [np.mean([Q[d, l].mean() for d in tr if lab[d] == l]) for l in (0, 1)]; pred = lambda v: (np.abs(v - mu[1]) < np.abs(v - mu[0])).astype(int)
            A.append((pred(Q[t, lab[t]]) == lab[t]).mean()); S.append((pred(Q[t, 1 - lab[t]]) == lab[t]).mean())
    print(f"one-number check, dose ratio {ratio}: unseen lab {np.mean(A):.3f}, dose swapped {np.mean(S):.3f}", flush=True)
