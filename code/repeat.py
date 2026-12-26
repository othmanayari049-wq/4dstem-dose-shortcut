"""Repeats with new random draws: exp 1-3 (3 repeats), exp 5 with the CNN (2 more seeds), and a dose-only baseline."""
import itertools, json, sys, numpy as np; from lib import *
out = {"exp1": {}, "dose_only": {}}
for r in (1, 1.2, 1.5, 2):
    L = []
    for rep in (11, 12, 13):
        F = {(d, h): feats(draw(d, round(1000 * r) if h else 1000, 192, seed=rep * 10 + h)) for d in ROBUST for h in (0, 1)}; A, W = [], []
        for c in [c for c in itertools.combinations(range(8), 4) if 0 in c]:
            lab = {d: int(i in c) for i, d in enumerate(ROBUST)}
            for t in ROBUST:
                tr = [d for d in ROBUST if GROUP[d] != GROUP[t]]
                if len({lab[d] for d in tr}) < 2: continue
                w = LR().fit(np.concatenate([F[d, lab[d]] for d in tr]), np.repeat([lab[d] for d in tr], 192)); A.append((w.predict(F[t, lab[t]]) == lab[t]).mean()); W.append((w.predict(F[t, 1 - lab[t]]) == lab[t]).mean())
        L.append([float(np.mean(A)), float(np.mean(W))])
    out["exp1"][r] = L; print(f"ratio {r}: unseen lab / swapped in 3 fresh repeats", [[round(x, 3) for x in q] for q in L], flush=True)
R = json.load(open("results/exp5_7.json")); rec = R["recorded"]; D = list(rec); lab = {d: int(d not in ROBUST) for d in D}; ok = {}
for t in D:       # threshold on log(electrons) learned from the other labs, nothing else
    tr = [d for d in D if GROUP[d] != GROUP[t]]; m = [np.mean([np.log(rec[d]) for d in tr if lab[d] == c]) for c in (0, 1)]; ok[t] = int((abs(np.log(rec[t]) - m[1]) < abs(np.log(rec[t]) - m[0])) == bool(lab[t]))
ba = np.mean([np.mean([ok[d] for d in D if lab[d] == c]) for c in (0, 1)]); out["dose_only"] = dict(per=ok, balanced=float(ba)); print("dose-only rule, balanced accuracy on unseen labs", round(ba, 3), ok)
json.dump(out, open("results/repeat.json", "w"))
