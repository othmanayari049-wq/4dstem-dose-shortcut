"""Exp 10: pretrained image networks. Frozen features + linear classifier, meaningless labels, unseen lab. Usage: exp10.py <timm model> <tag>"""
import sys, json, itertools, time, numpy as np, torch, timm, torch.nn.functional as F; from lib import *; torch.set_num_threads(1)
name, tag = sys.argv[1:3]; n = 80; M = timm.create_model(name, pretrained=True, num_classes=0, **(dict(img_size=224) if "dinov2" in name else {})).eval(); cfg = timm.data.resolve_model_data_config(M); mu, sd = (torch.tensor(cfg[k]).view(1, 3, 1, 1) for k in ("mean", "std"))
def img(p):                         # share of electrons, square root, fixed grey scale, enlarged to 224 px
    q = np.sqrt(np.clip(p / p.sum((1, 2), keepdims=True) * MASK.sum(), 0, None)) / 2; return F.interpolate(torch.tensor(np.clip(q, 0, 1), dtype=torch.float32)[:, None], size=224, mode="nearest" if False else "bilinear", align_corners=False).repeat(1, 3, 1, 1)
@torch.no_grad()
def emb(p): return torch.cat([M((x - mu) / sd) for x in img(p).split(16)]).numpy()
t0 = time.time(); G = {}
for d in ROBUST:
    for k, N, s in (("lo", 1000, 0), ("hi", 2000, 0), ("eq", 1000, 1)): G[d, k] = emb(draw(d, N, n, seed=s))
    print(d, f"{time.time() - t0:.0f} s", flush=True)
A, W, E = [], [], []
for c in [c for c in itertools.combinations(range(8), 4) if 0 in c]:
    lab = {d: int(i in c) for i, d in enumerate(ROBUST)}
    for t in ROBUST:
        tr = [d for d in ROBUST if GROUP[d] != GROUP[t]]
        if len({lab[d] for d in tr}) < 2: continue
        y = np.repeat([lab[d] for d in tr], n); g = lambda d, l: G[d, "hi" if l else "lo"]
        w = LR(.01).fit(np.concatenate([g(d, lab[d]) for d in tr]), y); A.append(float((w.predict(g(t, lab[t])) == lab[t]).mean())); W.append(float((w.predict(g(t, 1 - lab[t])) == lab[t]).mean()))
        e = lambda d, l: G[d, "eq" if l else "lo"]; w = LR(.01).fit(np.concatenate([e(d, lab[d]) for d in tr]), y); E.append(float((w.predict(e(t, lab[t])) == lab[t]).mean()))
print(f"{name}: unseen lab, ratio 2: tied {np.mean(A):.3f}, swapped {np.mean(W):.3f}, equal dose {np.mean(E):.3f}  ({len(A)} runs)")
json.dump(dict(model=name, tied=A, swapped=W, equal=E), open(f"results/exp10_{tag}.json", "w"))
