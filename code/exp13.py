"""Exp 13: logged training runs and views inside the models. Same data and settings as exps 1, 4 and 6; made after the main results, for the figures."""
import sys, json, itertools, numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn; from lib import *; import polar
torch.set_num_threads(1); n = 160; part = sys.argv[1]; su = lambda p: p / p.sum((1, 2), keepdims=True) * MASK.sum(); cs = [c for c in itertools.combinations(range(8), 4) if 0 in c]; GR = ["K3", "Cornell", "Strauch", "Sadri", "Ribet"]
if part == "cnn":                    # CNN of exp 4, evaluated every 6 steps
    P = {(d, k): su(draw(d, N, n, seed=s)) for d in ROBUST for k, N, s in (("lo", 1000, 0), ("hi", 2000, 0), ("eq", 1000, 1))}; out = []
    for ci, c in enumerate(cs[::6]):
        lab = {d: int(i in c) for i, d in enumerate(ROBUST)}
        for g in GR:
            tr = [d for d in ROBUST if GROUP[d] != g]; te = [d for d in ROBUST if GROUP[d] == g]
            if len({lab[d] for d in tr}) < 2: continue
            for mode in ("tied", "equal"):
                up = "hi" if mode == "tied" else "eq"; X = np.concatenate([P[d, up if lab[d] else "lo"] for d in tr]); y = torch.tensor(np.repeat([lab[d] for d in tr], n)); m, s = X.mean(), X.std() + 1e-9
                f = lambda q: torch.tensor(((q - m) / s).astype(np.float32))[:, None]; X = f(X); T = {"usual": [(f(P[d, up if lab[d] else "lo"]), lab[d]) for d in te], "swapped": [(f(P[d, "lo" if lab[d] else up]), lab[d]) for d in te]}
                torch.manual_seed(0); q = lambda i, o: [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]; net = nn.Sequential(*q(1, 12), *q(12, 24), *q(24, 48), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(48, 2)); steps = 6 * len(X) // 64
                o = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, 5e-3, total_steps=steps); r = dict(split=c, unseen=g, mode=mode, epoch=[], loss=[], train=[], usual=[], swapped=[])
                def ev(t):
                    net.eval()
                    with torch.no_grad():
                        z = torch.cat([net(b) for b in X.split(256)]); r["epoch"].append(t * 64 / len(X)); r["loss"].append(float(Fn.cross_entropy(z, y))); r["train"].append(float((z.argmax(1) == y).float().mean()))
                        for k in T: r[k].append(float(np.mean([(net(a).argmax(1) == l).float().mean() for a, l in T[k]])))
                    net.train()
                ev(0)
                for t in range(1, steps + 1):
                    i = torch.randint(len(X), (64,)); o.zero_grad(); Fn.cross_entropy(net(X[i]), y[i]).backward(); o.step(); sc.step()
                    if t % 6 == 0 or t == steps: ev(t)
                out.append(r); print(mode, g, c, f"loss {r['loss'][-1]:.3f} train {r['train'][-1]:.2f} usual {r['usual'][-1]:.2f} swapped {r['swapped'][-1]:.2f}", flush=True); json.dump(out, open("results/exp13_cnn.json", "w"))
if part == "polar":                  # polar network of exp 6, evaluated once per epoch
    LO, HI, N = 1000, 5000, 256; K = {"STO-Merlin": 0, "STO-EMPAD": 0, "MOSS-6": 1, "Zr-BTB": 1, "MIL-101": 1, "UiO-66": 1}; DIR = {"A": (["STO-Merlin", "MOSS-6", "Zr-BTB"], ["STO-EMPAD", "MIL-101", "UiO-66"]), "B": (["STO-EMPAD", "MIL-101", "UiO-66"], ["STO-Merlin", "MOSS-6", "Zr-BTB"])}
    Q = {(d, k): polar.norm(draw(d + "-p64", v, N, seed=s)) for d in K for k, v, s in (("lo", LO, 0), ("hi", HI, 0), ("lo2", LO, 2), ("hi2", HI, 2))}; out = []
    for mode in ("tied", "matched"):
        for dn, (a, b) in DIR.items():
            for seed in range(3):
                k1 = lambda d: "hi" if K[d] == 0 and mode == "tied" else "lo"; XY = [np.concatenate([Q[d, k1(d)][:N if K[d] == 0 else N // 2] for d in a if K[d] == c]) for c in (0, 1)]; torch.manual_seed(seed); rg = np.random.default_rng(seed); m = min(map(len, XY))
                X = torch.tensor(np.concatenate([x[rg.permutation(len(x))[:m]] for x in XY])); Y = torch.tensor(np.repeat([0, 1], m)); M = polar.Net(X.mean((0, 2))[None, :, None], X.std((0, 2))[None, :, None] + 1e-6); per = len(X) // 64; o = torch.optim.AdamW(M.parameters(), 2e-3, weight_decay=.05); sc = torch.optim.lr_scheduler.OneCycleLR(o, 4e-3, total_steps=25 * per)
                TE = {"usual": lambda d: "hi2" if K[d] == 0 else "lo2", "equal": lambda d: "lo2", "swapped": lambda d: "lo2" if K[d] == 0 else "hi2"}; r = dict(mode=mode, direction=dn, seed=seed, epoch=[], loss=[], train=[], usual=[], equal=[], swapped=[])
                def ev(e):
                    M.eval()
                    with torch.no_grad():
                        z = M(X); r["epoch"].append(e); r["loss"].append(float(Fn.cross_entropy(z, Y))); r["train"].append(float((z.argmax(1) == Y).float().mean()))
                        for k, te in TE.items(): ac = {d: float((M(torch.tensor(Q[d, te(d)])).argmax(1) == K[d]).float().mean()) for d in b}; r[k].append(float(np.mean([np.mean([v for d, v in ac.items() if K[d] == c]) for c in (0, 1)])))
                    M.train()
                ev(0)
                for t in range(1, 25 * per + 1):
                    i = torch.randint(len(X), (64,)); bt = torch.roll(X[i], int(torch.randint(polar.NT, (1,))), 2); bt = bt.flip(2) if torch.rand(1) < .5 else bt; o.zero_grad(); Fn.cross_entropy(M(bt), Y[i]).backward(); o.step(); sc.step()
                    if t % per == 0: ev(t // per)
                out.append(r); print(mode, dn, seed, f"loss {r['loss'][-1]:.3f} train {r['train'][-1]:.2f} usual {r['usual'][-1]:.2f} equal {r['equal'][-1]:.2f} swapped {r['swapped'][-1]:.2f}", flush=True)
    json.dump(out, open("results/exp13_polar.json", "w"))
if part == "inside":
    import timm; G = {(d, N): draw(d, N, 100, seed=7) for d in ROBUST for N in (1000, 2000)}; M = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).eval(); mu, sd = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
    def emb(p):
        q = np.sqrt(np.clip(su(p), 0, None)) / 2; x = Fn.interpolate(torch.tensor(np.clip(q, 0, 1), dtype=torch.float32)[:, None], size=224, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
        with torch.no_grad(): return torch.cat([M((b - mu) / sd) for b in x.split(20)]).numpy()
    E = {k: emb(v) for k, v in G.items()}; ks = list(E); X = np.concatenate([E[k] for k in ks]); X = X - X.mean(0); U, S_, V = np.linalg.svd(X, full_matrices=False); Z = U[:, :6] * S_[:6]; dose = np.repeat([k[1] for k in ks], 100); mat = np.repeat([ROBUST.index(k[0]) for k in ks], 100); var = S_ ** 2 / (S_ ** 2).sum()
    eta = lambda z, l: float(sum((l == a).sum() * (z[l == a].mean() - z.mean()) ** 2 for a in np.unique(l)) / ((z - z.mean()) ** 2).sum()); pc = [dict(pc=i + 1, variance=float(var[i]), by_dose=eta(Z[:, i], dose), by_material=eta(Z[:, i], mat)) for i in range(6)]; [print(p) for p in pc]
    W = []; F_ = {(d, N, s): feats(draw(d, N, 256, seed=s)) for d in ROBUST for N, s in ((1000, 0), (2000, 0), (1000, 1))}; W0 = []
    for c in cs: y = np.repeat([int(i in c) for i in range(8)], 256); W.append(LR().fit(np.concatenate([F_[d, 2000 if i in c else 1000, 0] for i, d in enumerate(ROBUST)]), y).M.coef_[0].tolist()); W0.append(LR().fit(np.concatenate([F_[d, 1000, 1 if i in c else 0] for i, d in enumerate(ROBUST)]), y).M.coef_[0].tolist())
    LV = [100, 300, 1000, 3000, 10000]; rough = lambda p: (np.square(np.diff(su(p), axis=2))[:, MASK[:, 1:] & MASK[:, :-1]].mean(1)); RG = {f"{d}|{N}": rough(draw(d, N, 200, seed=11)).tolist() for d in ROBUST for N in LV + [1200, 2000]}
    np.savez("results/exp13_inside.npz", Z=Z, dose=dose, mat=mat); json.dump(dict(pc=pc, weights=W, weights_equal=W0, rough=RG), open("results/exp13_inside.json", "w"))
