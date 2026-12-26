"""Experiments 1-3 with the simple model: meaningless labels, dose ratios, swapped dose."""
import itertools, json, numpy as np; from lib import *
B = 1000; RAT = [1, 1.05, 1.1, 1.2, 1.5, 2, 5]
F = {(d, r, s): feats(draw(d, round(B * r), 256, seed=s)) for d in ROBUST for r in RAT for s in ((0, 1) if r == 1 else (0,))}
splits = [c for c in itertools.combinations(range(8), 4) if 0 in c]; out = []
for si, c in enumerate(splits):
    lab = {d: int(i in c) for i, d in enumerate(ROBUST)}
    for r in RAT:
        acc, sw = [], []
        for t in ROBUST:
            tr = [d for d in ROBUST if GROUP[d] != GROUP[t]]
            if len({lab[d] for d in tr}) < 2: continue
            g = lambda d, l: F[(d, r if l else 1, 0)]      # label 1 = higher dose
            X = np.concatenate([g(d, lab[d]) for d in tr]); y = np.repeat([lab[d] for d in tr], 256); w = LR().fit(X, y)
            acc.append((w.predict(g(t, lab[t])) == lab[t]).mean()); sw.append((w.predict(g(t, 1 - lab[t])) == lab[t]).mean())
        out.append(dict(split=si, ratio=r, unseen_lab=float(np.mean(acc)), swapped=float(np.mean(sw)), per_lab=[float(a) for a in acc]))
json.dump(out, open("results/exp1_3.json", "w"))
for r in RAT:
    a = np.array([o["unseen_lab"] for o in out if o["ratio"] == r]); s = np.array([o["swapped"] for o in out if o["ratio"] == r]); print(f"ratio {r:5}: unseen lab {a.mean():.3f} (range over 35 splits {a.min():.3f}-{a.max():.3f})   dose swapped {s.mean():.3f}")
