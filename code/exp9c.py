"""Exp 9 control: many recorded frames added, then cut back by computer to the count of a single frame. Usage: exp9c.py <hub> <pilot>"""
import sys, itertools, json, numpy as np; from lib import *; src = open(os.path.join(os.path.dirname(__file__), "exp9.py")).read().split("T = {}")[0]; exec(src)
r = np.random.default_rng(3); P = {(d, h): feats(draw(d, (1000, 2000)[h], 160, seed=h)) for d in ROBUST for h in (0, 1)}; out = {}
def cut(p, N):                     # patterns on the common grid hold whole electrons, so they can be thinned exactly
    v = p.reshape(len(p), -1).astype(np.int64); return np.stack([r.multivariate_hypergeometric(a, min(N, a.sum()), method="marginals") for a in v]).reshape(p.shape).astype(np.float32)
for nm in ("MIL-101", "UiO-66"):
    big, e = frames(nm, 16); lo, e1 = frames(nm, 2); mid, e6 = frames(nm, 6); out[nm] = {f"16 frames ({e:.0f} e)": feats(big), f"16 frames cut to {e1:.0f} e": feats(cut(big, int(e1))), f"2 frames ({e1:.0f} e)": feats(lo), f"6 frames ({e6:.0f} e)": feats(mid), f"16 frames cut to {e6:.0f} e": feats(cut(big, int(e6)))}
R = {nm: {k: [] for k in v} for nm, v in out.items()}
for c in [c for c in itertools.combinations(range(8), 4) if 0 in c]:
    w = LR().fit(np.concatenate([P[d, int(i in c)] for i, d in enumerate(ROBUST)]), np.repeat([int(i in c) for i in range(8)], 160))
    for nm, v in out.items():
        for k, x in v.items(): R[nm][k].append(float(w.predict(x).mean()))
for nm, v in R.items(): print(nm, {k: round(float(np.mean(a)), 3) for k, a in v.items()})
json.dump(R, open("results/exp9c.json", "w"))
