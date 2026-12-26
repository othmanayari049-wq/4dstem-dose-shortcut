"""Exp 6: SrTiO3 vs frameworks, train on two labs, test on two other labs. Which training and testing recipe survives a dose swap?"""
import json, numpy as np, torch; from lib import *; import polar; torch.set_num_threads(1)
LO, HI, n = 1000, 5000, 256; K = {"STO-Merlin": 0, "STO-EMPAD": 0, "MOSS-6": 1, "Zr-BTB": 1, "MIL-101": 1, "UiO-66": 1}
DIR = {"A": (["STO-Merlin", "MOSS-6", "Zr-BTB"], ["STO-EMPAD", "MIL-101", "UiO-66"]), "B": (["STO-EMPAD", "MIL-101", "UiO-66"], ["STO-Merlin", "MOSS-6", "Zr-BTB"])}
rng = np.random.default_rng(0); U = np.exp(rng.uniform(np.log(300), np.log(LO), n)).astype(int); Q = {}
for d in K:
    for k, N, s in (("lo", LO, 0), ("hi", HI, 0), ("rand", U, 1), ("lo2", LO, 2), ("hi2", HI, 2)): Q[d, k] = draw(d + "-p64", N, n, seed=s)
TRAIN = {"dose tied to label (5:1)": lambda d: "hi" if K[d] == 0 else "lo", "matched dose": lambda d: "lo", "random low dose": lambda d: "rand", "ideal: all at high dose": lambda d: "hi"}
TEST = {"usual doses": lambda d: "hi2" if K[d] == 0 else "lo2", "equal, low": lambda d: "lo2", "equal, high": lambda d: "hi2", "swapped doses": lambda d: "lo2" if K[d] == 0 else "hi2"}; out = []
for model in ("simple", "network"):
    for tn, tr in TRAIN.items():
        row = {}
        for dn, (a, b) in DIR.items():
            for seed in range(1 if model == "simple" else 5):
                XY = [np.concatenate([Q[d, tr(d)][: n if K[d] == 0 else n // 2] for d in a if K[d] == c]) for c in (0, 1)]
                if model == "simple": w = LR().fit(feats(np.concatenate(XY)), np.repeat([0, 1], [len(q) for q in XY])); pr = lambda p: w.predict(feats(p))
                else: M = polar.fit([(polar.norm(q), c) for c, q in enumerate(XY)], seed, 25); pr = lambda p: M(torch.tensor(polar.norm(p))).argmax(1).detach().numpy()
                for ten, te in TEST.items():
                    ac = [float((pr(Q[d, te(d)]) == K[d]).mean()) for d in b]; s = [x for x, d in zip(ac, b) if K[d] == 0]; m = [x for x, d in zip(ac, b) if K[d] == 1]
                    v = (np.mean(s) + np.mean(m)) / 2; row.setdefault(ten, []).append(v); out.append(dict(model=model, train=tn, test=ten, direction=dn, seed=seed, acc=float(v), per=dict(zip(b, ac))))
        print(f"{model:8s}{tn:26s}" + "  ".join(f"{k}: {np.mean(v[:len(v)//2]):.2f}/{np.mean(v[len(v)//2:]):.2f}" for k, v in row.items()), flush=True)
json.dump(out, open("results/exp6.json", "w"))
