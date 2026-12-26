"""Exp 10b: ResNet-18 (ImageNet start) trained end to end, 4 splits x every unseen lab, 1,000 electrons vs 2,000."""
import json, itertools, time, numpy as np, torch, timm, torch.nn.functional as F; from lib import *; torch.set_num_threads(1); n = 160
def img(p): q = np.sqrt(np.clip(p / p.sum((1, 2), keepdims=True) * MASK.sum(), 0, None)) / 2; return F.interpolate(torch.tensor(np.clip(q, 0, 1), dtype=torch.float32)[:, None], size=96, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
P = {(d, k): img(draw(d, N, n, seed=s)) for d in ROBUST for k, N, s in (("lo", 1000, 0), ("hi", 2000, 0), ("eq", 1000, 1))}; mu, sd = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
def fit(X, y, seed, ep=4):
    torch.manual_seed(seed); M = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=2).train(); T = ep * len(X) // 32; o = torch.optim.AdamW(M.parameters(), 3e-4, weight_decay=.01); sc = torch.optim.lr_scheduler.OneCycleLR(o, 1e-3, total_steps=T)
    for _ in range(T):
        i = torch.randint(len(X), (32,)); b = torch.rot90(X[i], int(torch.randint(4, (1,))), (2, 3)); o.zero_grad(); F.cross_entropy(M((b - mu) / sd), y[i]).backward(); o.step(); sc.step()
    return M.eval()
@torch.no_grad()
def acc(M, x, l): return float((torch.cat([M((q - mu) / sd) for q in x.split(64)]).argmax(1) == l).float().mean())
cs = [c for c in itertools.combinations(range(8), 4) if 0 in c][::9]; R = []; t0 = time.time()
for ci, c in enumerate(cs):
    lab = {d: int(i in c) for i, d in enumerate(ROBUST)}
    for g in ("K3", "Cornell", "Strauch", "Sadri", "Ribet"):
        tr = [d for d in ROBUST if GROUP[d] != g]; te = [d for d in ROBUST if GROUP[d] == g]
        if len({lab[d] for d in tr}) < 2: continue
        y = torch.tensor(np.repeat([lab[d] for d in tr], n)); M = fit(torch.cat([P[d, "hi" if lab[d] else "lo"] for d in tr]), y, ci)
        r = dict(split=c, unseen=g, tied=[acc(M, P[d, "hi" if lab[d] else "lo"], lab[d]) for d in te], swapped=[acc(M, P[d, "lo" if lab[d] else "hi"], lab[d]) for d in te])
        if ci < 2: E = fit(torch.cat([P[d, "eq" if lab[d] else "lo"] for d in tr]), y, ci); r["equal"] = [acc(E, P[d, "eq" if lab[d] else "lo"], lab[d]) for d in te]
        R.append(r); json.dump(R, open("results/exp10_finetune.json", "w")); print(f"{time.time() - t0:.0f} s", r, flush=True)
f = lambda k: [a for r in R if k in r for a in r[k]]; print(f"ResNet-18 trained end to end: tied {np.mean(f('tied')):.3f}, swapped {np.mean(f('swapped')):.3f}, equal dose {np.mean(f('equal')):.3f} ({len(R)} trainings)")
