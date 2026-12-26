"""Exp 5: robust vs fragile at recorded doses, then remove electrons. Exp 7: two real recordings of PdH at different dose."""
import json, sys, itertools, numpy as np; from lib import *; import importlib; e4 = None
import torch; torch.set_num_threads(1)
sys.argv = ["x"]; src = open(os.path.join(os.path.dirname(__file__), "exp4.py")).read().split("if __name__")[0].replace("torch.manual_seed(0)", f"torch.manual_seed({os.environ.get('SD', 0)})"); exec(src)   # reuse CNN and su()
from sklearn.linear_model import LogisticRegression
class BLR(LR):
    def fit(s, X, y): s.m, s.d = X.mean(0), X.std(0) + 1e-9; s.M = LogisticRegression(max_iter=3000, class_weight="balanced").fit((X - s.m) / s.d, y); return s
FR = ["MOSS-6", "Zr-BTB", "MIL-101", "UiO-66", "Zeolite-Beta", "Apoferritin"]; D = ROBUST + FR; lab = {d: int(d in FR) for d in D}; n = 160
if os.environ.get("LI_CORNELL"): GROUP["MOSS-6"] = GROUP["Zr-BTB"] = "Cornell"     # sensitivity check: shared co-author
if os.environ.get("MERGE_EPFL"): GROUP["SrYbF5"] = GROUP["Apoferritin"] = GROUP["STO-Merlin"] = "EPFL-LBL-Julich"     # sensitivity check: shared co-authors
POOL = {d: 16 if d in FR else 1 for d in D}
rec = {d: int(.9 * np.median(np.concatenate([P[:, m].sum(1) for P, c in raw(d) for m in [np.hypot(*(np.mgrid[:P.shape[1], :P.shape[1]] - np.array(c[:2])[:, None, None])) < HALF * c[2]]])) / POOL[d]) for d in D}
print("electrons per recorded pattern (x0.9):", rec); R = {"recorded": rec}
sd = int(os.environ.get("SD", 0)); nat = {d: draw(d, rec[d], n, seed=100 * sd) for d in D}; m100 = {d: draw(d, 90, n, seed=3) for d in D}; m1400 = {d: draw(d, 1400, n, seed=3) for d in D}
LV = [30000, 10000, 3000, 1000, 300, 90]; thin = {(d, N): draw(d, N, n, seed=5 + 100 * sd) for d in ROBUST for N in LV if N < rec[d]}
for kind, Mo, f in [q for q in (("simple", BLR, feats), ("CNN", CNN, su)) if q[0] in os.environ.get("MODELS", "simple CNN")]:
    N_, A, B14 = ({d: f(q[d]) for d in D} for q in (nat, m100, m1400)); T = {k: f(p) for k, p in thin.items()}
    def tr(Q, g):
        ds = [d for d in D if GROUP[d] != g]; X = np.concatenate([Q[d] for d in ds]); y = np.repeat([lab[d] for d in ds], n)
        if kind == "CNN":
            r = np.random.default_rng(0); i = [np.nonzero(y == c)[0] for c in (0, 1)]; k = max(map(len, i)); j = np.concatenate([r.choice(q, k) if len(q) < k else q for q in i]); X, y = X[j], y[j]
        return Mo().fit(X, y)
    out = dict(natural={}, matched90={}, matched1400={}, removal={}, removal_matched={})
    for g in sorted(set(GROUP[d] for d in D)):
        w, v, u = tr(N_, g), tr(A, g), tr(B14, g)
        for d in [d for d in D if GROUP[d] == g]:
            out["natural"][d] = float((w.predict(N_[d]) == lab[d]).mean()); out["matched90"][d] = float((v.predict(A[d]) == lab[d]).mean()); out["matched1400"][d] = float((u.predict(B14[d]) == lab[d]).mean())
            if d in ROBUST: out["removal"][d] = {N: float((w.predict(T[d, N]) == 1).mean()) for N in LV if (d, N) in T}
    ba = lambda q: float(np.mean([np.mean([q[d] for d in L]) for L in (ROBUST, FR)])); out["balanced"] = {k: ba(out[k]) for k in ("natural", "matched90", "matched1400")}; R[kind] = out
    print("\n==", kind, "balanced accuracy on unseen labs:", {k: round(v, 3) for k, v in out["balanced"].items()}); 
    for d in D: print(f"  {d:13s} recorded {out['natural'][d]:.2f}  matched90 {out['matched90'][d]:.2f}  matched1400 {out['matched1400'][d]:.2f}   called fragile after removal: {out['removal'].get(d, '')}")
TR = ["La3Ni2O7", "Si", "STO-Merlin"]; lo, hi = 30000, 72000; P = {(d, h): draw(d, hi if h else lo, n) for d in TR for h in (0, 1)}
te = {"recorded at low dose (PdH-200k)": draw("PdH-200k", lo, n), "recorded at high dose (PdH-500k)": draw("PdH-500k", hi, n), "high-dose scan thinned by computer": draw("PdH-500k", lo, n, seed=2)}
R["real_pair"] = {}
for kind, Mo, f in [q for q in (("simple", LR, feats), ("CNN", CNN, su)) if q[0] in os.environ.get("MODELS", "simple CNN")]:
    res = {k: [] for k in te}
    for c in [q for k in (1, 2) for q in itertools.combinations(range(3), k)]:
        X = np.concatenate([f(P[d, int(i in c)]) for i, d in enumerate(TR)]); y = np.repeat([int(i in c) for i in range(3)], n); w = Mo().fit(X, y)
        for k in te: res[k].append(float(w.predict(f(te[k])).mean()))
    R["real_pair"][kind] = res; print("\nPdH", kind, {k: (round(np.mean(v), 2), [round(a, 2) for a in v]) for k, v in res.items()})
json.dump(R, open(f"results/exp5_7{os.environ.get('TAG', '')}.json", "w"))
