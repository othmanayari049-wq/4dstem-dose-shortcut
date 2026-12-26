"""Exp 2b (added after exp 1-3): does it hold at other electron counts, and when some labs do not follow the dose pattern?"""
import itertools, json, numpy as np; from lib import *
out = []; n = 192
def run(D, F, lab, high):       # high[d]: does dataset d get the higher dose
    a = []
    for t in D:
        tr = [d for d in D if GROUP[d] != GROUP[t]]
        if len({lab[d] for d in tr}) < 2: a.append(np.nan); continue
        w = LR().fit(np.concatenate([F[d, high[d]] for d in tr]), np.repeat([lab[d] for d in tr], n)); a.append((w.predict(F[t, high[t]]) == lab[t]).mean())
    return np.array(a)
for B in (100, 300, 1000, 3000, 10000):
    D = [d for d in ROBUST if B < 3000 or d != "SrYbF5"]      # SrYbF5 scans have too few electrons for the top levels
    if B == 10000: D = [d for d in D if d != "STO-EMPAD"]
    lo = {(d, 0): feats(draw(d, B, n)) for d in D}; k = len(D) // 2; cs = [c for c in itertools.combinations(range(len(D)), k)]; cs = [c for c in cs if len(D) % 2 or 0 in c]
    for r in (1, 1.2, 1.5, 2):
        F = {**lo, **{(d, 1): feats(draw(d, round(B * r), n, seed=1 if r == 1 else 0)) for d in D}}
        A = [np.nanmean(run(D, F, {d: int(i in c) for i, d in enumerate(D)}, {d: int(i in c) for i, d in enumerate(D)})) for c in cs]
        out.append(dict(test="level", base=B, ratio=r, acc=[float(v) for v in A])); print(f"base {B:6d} ratio {r}: unseen lab {np.mean(A):.3f} ({np.min(A):.3f}-{np.max(A):.3f}), {len(D)} datasets, {len(cs)} splits", flush=True)
D = ROBUST; F = {(d, h): feats(draw(d, 2000 if h else 1000, n)) for d in D for h in (0, 1)}; cs = [c for c in itertools.combinations(range(8), 4)]
for k in (0, 1, 2, 3):
    ok, br = [], []
    for c in cs:
        lab = {d: int(i in c) for i, d in enumerate(D)}
        for b in itertools.islice(itertools.combinations(range(8), k), 0, None, max(1, k * 3)):
            a = run(D, F, lab, {d: 1 - lab[d] if i in b else lab[d] for i, d in enumerate(D)}); m = np.isin(np.arange(8), b); ok.append(np.nanmean(a[~m])); br.append(np.nanmean(a[m]) if k else np.nan)
    out.append(dict(test="exceptions", k=k, follow=[float(v) for v in ok], broken=[float(v) for v in br])); print(f"{k} of 8 labs break the pattern: unseen lab that follows it {np.mean(ok):.3f}, unseen lab that breaks it {np.mean(br):.3f}", flush=True)
json.dump(out, open("results/exp2b.json", "w"))
