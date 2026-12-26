import json, os, sys, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); from geometry import S, HALF
CACHE = os.path.join(os.path.dirname(__file__), "..", "cache"); FOOT, JR, JC = .03, .04, .03
yy, xx = np.mgrid[:S, :S] + .5 - S / 2; RR = np.hypot(yy, xx) / (S / 2); TH = np.arctan2(yy, xx); MASK = RR < .9
ROBUST = ["STO-Merlin", "STO-EMPAD", "NaNbO3", "La3Ni2O7", "Si", "Diamond", "PdH-500k", "SrYbF5"]
# Corrected 25 Dec 2026: NaNbO3 (hub card wrongly says NdNiO3) and PdH are both from the Muller group, Cornell
GROUP = {"La3Ni2O7": "K3", "Si": "K3", "Diamond": "K3", "PdH-500k": "Cornell", "PdH-200k": "Cornell", "STO-Merlin": "Strauch", "STO-EMPAD": "Sadri", "NaNbO3": "Cornell", "SrYbF5": "Ribet",
         "MOSS-6": "Li", "Zr-BTB": "Li", "MIL-101": "Zhang", "UiO-66": "Zhang", "Zeolite-Beta": "Zhang", "Apoferritin": "Kucukoglu", "MAPbI3": "Yuan"}
_c = {}
def raw(name):
    if name not in _c:
        z = np.load(os.path.join(CACHE, name + ".npz")); _c[name] = [(z[f"P{i}"].astype(np.int64), z[f"c{i}"]) for i in range(int(z["n"]))]
    return _c[name]
def draw(name, N, n=256, seed=0):
    """n patterns of exactly N electrons (N may be an array), taken without replacement from recorded electrons and put on the common grid
    with the same total blur and the same random size / position / rotation for every dataset."""
    rng = np.random.default_rng([seed, sum(map(ord, name))]); parts = raw(name); out = []
    N = np.broadcast_to(np.asarray(N), (n,)); info = []
    for P, c in parts:
        k = P.shape[1]; Y, X = np.mgrid[:k, :k]; inn = np.hypot(Y - c[0], X - c[1]) < HALF * c[2]; info.append((P[:, inn], Y[inn], X[inn], c, np.sqrt(FOOT ** 2 - 1 / 12 / c[2] ** 2)))
    pool = [(a, i) for a in range(len(parts)) for i in range(len(parts[a][0]))]; order = rng.permutation(len(pool)); j = 0
    while len(out) < n:
        assert j < len(order) * 3, f"{name}: not enough electrons for N={N[len(out)]}"
        a, i = pool[order[j % len(order)]]; j += 1; V, Yi, Xi, c, ex = info[a]; v = V[i]; m = int(N[len(out)])
        if v.sum() < m: continue
        h = np.repeat(np.arange(len(v)), rng.multivariate_hypergeometric(v, m, method="marginals"))
        y = (Yi[h] + rng.uniform(-.5, .5, m) - c[0]) / c[2] + rng.normal(0, ex, m); x = (Xi[h] + rng.uniform(-.5, .5, m) - c[1]) / c[2] + rng.normal(0, ex, m)
        t = rng.uniform(0, 2 * np.pi); s = 1 + rng.uniform(-JR, JR); d = rng.uniform(-JC, JC, 2); y, x = y * np.cos(t) - x * np.sin(t), y * np.sin(t) + x * np.cos(t)
        out.append(np.histogram2d(y * s + d[0], x * s + d[1], S, [[-HALF, HALF]] * 2)[0] * MASK)
    return np.array(out, np.float32)
_B = np.clip((RR / .9 * 12).astype(int), 0, 12)
def feats(p):
    """rotation-invariant summary: share per ring, spread per ring, angular harmonics"""
    p = p / p.sum((1, 2), keepdims=True) * MASK.sum(); f = [p[:, _B == i].mean(1) for i in range(12)] + [p[:, _B == i].std(1) for i in range(2, 12)]
    for lo, hi in ((.1, .45), (.45, .8)):
        m = (RR > lo) & (RR < hi); f += [np.abs((p[:, m] * np.exp(1j * k * TH[m])).mean(1)) for k in range(1, 9)]
    return np.stack(f, 1)
class LR:
    def __init__(s, C=1.): s.C = C
    def fit(s, X, y):
        from sklearn.linear_model import LogisticRegression
        s.m, s.d = X.mean(0), X.std(0) + 1e-9; s.M = LogisticRegression(C=s.C, max_iter=3000).fit((X - s.m) / s.d, y); return s
    def predict(s, X): return s.M.predict((X - s.m) / s.d)
