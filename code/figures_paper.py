"""All data figures of the paper, drawn from saved results and recorded data. Usage: figures_paper.py <out dir> [figure names]"""
import sys, os, json, itertools, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker; from matplotlib.patches import Circle; from lib import *; import lib
OUT = sys.argv[1]; ONLY = sys.argv[2:]; B, O, T, G, INK, MUT = "#2166ac", "#e66101", "#1b9e77", "#8a8a8a", "#1a1a1a", "#555555"; W2, W1 = 7.2, 3.45
plt.rcParams.update({"font.size": 7.5, "font.family": "Liberation Sans", "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": INK, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "legend.fontsize": 7, "legend.frameon": False, "pdf.fonttype": 42, "lines.linewidth": 1.4, "axes.titlesize": 7.5, "axes.titlepad": 4})
J = lambda n: json.load(open(f"results/{n}.json")); IM = np.load("results/images.npz"); CM = plt.get_cmap("inferno").copy(); CM.set_bad("#d9d9d9")
NM = {"STO-Merlin": "SrTiO$_3$ (Merlin)", "STO-EMPAD": "SrTiO$_3$ (EMPAD)", "NaNbO3": "NaNbO$_3$", "La3Ni2O7": "La$_3$Ni$_2$O$_7$", "PdH-500k": "PdH", "SrYbF5": "SrYbF$_5$/CaF$_2$", "Zeolite-Beta": "Zeolite Beta", "Au": "Gold", "Gd2O3": "Gd$_2$O$_3$"}; nm = lambda d: NM.get(d, d)
FRG = ["Apoferritin", "Zeolite-Beta", "MIL-101", "UiO-66", "Zr-BTB", "MOSS-6"]; REC = {k: v / .9 for k, v in J("exp5_7")["recorded"].items()}; su = lambda p: p / p.sum((1, 2), keepdims=True) * MASK.sum(); FIG = {}
def fig(f): FIG[f.__name__] = f; return f
def save(f, n): f.savefig(f"{OUT}/{n}.pdf", bbox_inches="tight", pad_inches=.02, dpi=400); f.savefig(f"{OUT}/{n}.png", bbox_inches="tight", pad_inches=.02, dpi=200); plt.close(f); print(n, flush=True)
def tag(a, t, x=-.02, y=1.03, **k): a.text(x, y, f"({t})", transform=a.transAxes, fontsize=8.5, fontweight="bold", ha=k.get("ha", "right"), va="bottom", color=INK)
def pic(a, q, vmax=None, vmin=0, cmap=None): a.imshow(q, cmap=cmap or CM, vmin=vmin, vmax=vmax if vmax else np.nanpercentile(q, 99.7), interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]
def crop(q, c, r=1.35):              # square window of r beam radii around the beam centre; outside the detector = grey
    h = int(round(r * c[2])); y, x = int(round(c[0])), int(round(c[1])); o = np.full((2 * h + 1, 2 * h + 1), np.nan); ys, xs = np.arange(y - h, y + h + 1), np.arange(x - h, x + h + 1); a, b = (ys >= 0) & (ys < q.shape[0]), (xs >= 0) & (xs < q.shape[1]); o[np.ix_(a, b)] = q[np.ix_(ys[a], xs[b])]; return o
num = lambda v: f"{v:,.0f}".replace(",", "\u2009") if v >= 10000 else f"{v:.0f}"; r3 = lambda v: float(f"{v:.3g}") if v >= 1000 else float(f"{v:.2g}")
@fig
def gallery():
    L = sorted(ROBUST, key=lambda d: -REC[d]) + sorted(FRG, key=lambda d: -REC[d]); f, ax = plt.subplots(5, 7, figsize=(W2, 4.72), gridspec_kw=dict(wspace=.05, hspace=.05, height_ratios=[1, 1, .24, 1, 1])); [a.axis("off") for a in ax[2]]
    for i, d in enumerate(L):
        r, k = (0, i) if i < 7 else (3, i - 7); c = IM[d + "|c"]; one = IM[d + "|one"]; pic(ax[r, k], np.sqrt(crop(one[0], c))); pic(ax[r + 1, k], np.sqrt(crop(IM[d + "|mean"], c)))
        ax[r, k].set_title(nm(d), color=B if d in ROBUST else O, fontweight="bold", fontsize=7.2); ax[r, k].text(.03, .03, num(r3(REC[d])) + " e$^-$", transform=ax[r, k].transAxes, color="white", fontsize=6.3, va="bottom", bbox=dict(fc="#000000", ec="none", pad=.8, alpha=.65)); h = (ax[r + 1, k].get_xlim()[1] - .5) / 2 + .25; ax[r + 1, k].add_patch(Circle((h, h), .9 * 1.14 * c[2], fill=False, ec="white", lw=.6, ls=(0, (3, 2))))
    for r in (0, 3): ax[r, 0].set_ylabel("one pattern"); ax[r + 1, 0].set_ylabel("average")
    save(f, "gallery")
def series(name, Ns, seed=3, idx=0):  # the same recorded pattern with electrons removed step by step, on the common grid, no random rotation
    P, c = raw(name)[0]; r = np.random.default_rng(seed); k = P.shape[1]; Y, X = np.mgrid[:k, :k]; m = np.hypot(Y - c[0], X - c[1]) < HALF * c[2]; v = P[idx][m]; y, x = Y[m], X[m]; ex = np.sqrt(FOOT ** 2 - 1 / 12 / c[2] ** 2); h = np.repeat(np.arange(len(v)), v); r.shuffle(h); n = len(h)
    a = (y[h] + r.uniform(-.5, .5, n) - c[0]) / c[2] + r.normal(0, ex, n); b = (x[h] + r.uniform(-.5, .5, n) - c[1]) / c[2] + r.normal(0, ex, n); return [np.where(MASK, np.histogram2d(a[:N], b[:N], S, [[-HALF, HALF]] * 2)[0], np.nan) for N in [n] + Ns], n
@fig
def dose_series():
    Ns = [10000, 3000, 2000, 1000, 300, 100]; f = plt.figure(figsize=(W2, 4.75)); g = f.add_gridspec(2, 1, height_ratios=[1.62, 1], hspace=.24); a = g[0].subgridspec(3, 7, wspace=.05, hspace=.05); rows = ("NaNbO3", "La3Ni2O7", "STO-EMPAD")
    for i, d in enumerate(rows):
        q, n = series(d, Ns, idx=4)
        for k, p in enumerate(q):
            ax = f.add_subplot(a[i, k]); s = np.sqrt(p / np.nansum(p) * MASK.sum()); pic(ax, s, vmax=np.nanpercentile(np.sqrt(q[0] / np.nansum(q[0]) * MASK.sum()), 99.5) * (1 if k == 0 else 1.15 if k < 3 else 1.6 if k < 5 else 3 if k == 5 else 5))
            if i == 0: ax.set_title("as recorded" if k == 0 else num(Ns[k - 1]) + " e$^-$")
            if k == 0: ax.set_ylabel(nm(d).replace(" (EMPAD)", "")); ax.text(.03, .02, num(r3(n)), transform=ax.transAxes, color=INK, fontsize=6.2)
            if i == 0 and k == 0: tag(ax, "a", y=1.05)
    b = g[1].subgridspec(1, 2, wspace=.28); R = J("exp13_inside")["rough"]; ax = f.add_subplot(b[0]); LV = [100, 300, 1000, 3000, 10000]
    for i, d in enumerate(ROBUST): ax.plot(LV, [np.mean(R[f"{d}|{N}"]) for N in LV], color=B, alpha=.45, lw=1, marker="o", ms=2.5, label="eight robust scans" if i == 0 else None)
    k = np.mean([np.mean(R[f"{d}|100"]) for d in ROBUST]) * 100; ax.plot(LV, [k / N for N in LV], color=INK, lw=1.2, ls=(0, (4, 2)), label="counting noise, 1/$N$"); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("electrons per pattern, $N$"); ax.set_ylabel("pixel roughness"); ax.legend(loc="lower left"); tag(ax, "b", x=-.12)
    ax = f.add_subplot(b[1]); bins = np.linspace(1.2, 3.9, 80)
    for N, c, l in ((2000, B, "2000 e$^-$"), (1200, T, "1200 e$^-$"), (1000, O, "1000 e$^-$")): v = np.concatenate([R[f"{d}|{N}"] for d in ROBUST]); ax.hist(v, bins, color=c, alpha=.55, label=l, lw=0)
    ax.set_xlabel("pixel roughness of one pattern"); ax.set_ylabel("patterns (all eight scans)"); ax.legend(loc="upper right"); tag(ax, "c", x=-.12); save(f, "dose_series")
@fig
def recorded_dose():
    o = sorted(REC, key=REC.get); f, a = plt.subplots(figsize=(W1, 2.7))
    for i, d in enumerate(o): r = d in ROBUST; a.plot([1, REC[d]], [i, i], color="#e2e2e2", lw=.8, zorder=1); a.scatter(REC[d], i, s=26, color=B if r else O, marker="o" if r else "D", zorder=3, label="robust" if r else "beam-sensitive")
    a.set_xscale("log"); a.set_xlim(50, 7e5); a.set_yticks(range(len(o)), [nm(d) for d in o]); a.tick_params(axis="y", length=0); a.set_xlabel("electrons per recorded pattern"); h, l = a.get_legend_handles_labels(); u = dict(zip(l, h)); a.legend(u.values(), u.keys(), loc="lower right"); save(f, "recorded_dose")
@fig
def training():
    C, P = J("exp13_cnn"), J("exp13_polar"); f, ax = plt.subplots(1, 4, figsize=(W2, 1.95), gridspec_kw=dict(wspace=.42)); gx = np.linspace(0, 6, 60)
    def band(a, R, k, c, l, x="epoch", ls="-"): v = np.array([np.interp(gx if x == "epoch" else np.arange(26), r["epoch"], r[k]) for r in R]); X = gx if x == "epoch" else np.arange(26); a.fill_between(X, np.percentile(v, 10, 0), np.percentile(v, 90, 0), color=c, alpha=.15, lw=0); a.plot(X, v.mean(0), color=c, label=l, ls=ls)
    ti, eq = [r for r in C if r["mode"] == "tied"], [r for r in C if r["mode"] == "equal"]; band(ax[0], ti, "loss", B, "dose tied to label"); band(ax[0], eq, "loss", G, "equal dose"); ax[0].set_ylabel("training loss"); ax[0].set_yscale("log"); ax[0].set_ylim(1e-3, 60); ax[0].legend(loc="upper right", bbox_to_anchor=(1.08, 1.04), handlelength=1.2, fontsize=6.4)
    band(ax[1], ti, "train", INK, "training", ls=(0, (4, 2))); band(ax[1], ti, "usual", B, "usual"); band(ax[1], ti, "swapped", O, "swapped"); band(ax[2], eq, "train", INK, "training data", ls=(0, (4, 2))); band(ax[2], eq, "usual", G, "unseen group"); m = [r for r in P if r["mode"] == "matched"]; band(ax[3], m, "train", INK, "training data", "e", (0, (4, 2))); band(ax[3], m, "equal", T, "unseen, matched", "e")
    for a, t in zip(ax[1:], ("CNN, dose tied", "CNN, equal dose", "polar network, matched")): a.set_ylim(-.03, 1.05); a.set_ylabel("accuracy"); a.set_title(t); a.legend(loc="center right" if a is ax[1] else "lower right", bbox_to_anchor=(1.06, .5) if a is ax[1] else (1.04, 0), handlelength=1.1, fontsize=6.4, handletextpad=.4)
    ax[0].set_title("CNN"); [a.set_xlabel("epoch") for a in ax]; [tag(a, t, x=-.2) for a, t in zip(ax, "abcd")]; save(f, "training"); print(len(ti), len(eq), len(m))
@fig
def meaningless():
    E = J("exp1_3"); rt = sorted({e["ratio"] for e in E}); f, (a, b) = plt.subplots(1, 2, figsize=(W2, 2.35), gridspec_kw=dict(wspace=.24))
    for key, c, m in (("unseen_lab", B, "o"), ("swapped", O, "s")): q = [np.array([e[key] for e in E if e["ratio"] == r]) for r in rt]; a.fill_between(range(len(rt)), [v.min() for v in q], [v.max() for v in q], color=c, alpha=.14, lw=0); a.plot(range(len(rt)), [v.mean() for v in q], color=c, marker=m, ms=4)
    for x in (a, b): x.axhline(.5, color=G, lw=.7, ls=(0, (4, 3))); x.set_ylim(-.03, 1.05); x.set_ylabel("accuracy on unseen group")
    a.set_xticks(range(len(rt)), [str(r) for r in rt]); a.set_xlabel("dose ratio between the two labels (1000 e$^-$ in the lower one)"); a.text(5, .92, "usual doses", ha="center", va="top", color=B); a.text(5, .06, "doses swapped", ha="center", va="bottom", color=O); L = [e for e in J("exp2b") if e["test"] == "level"]; bs = sorted({e["base"] for e in L})
    for r, c, m in ((2, "#08306b", "o"), (1.5, B, "s"), (1.2, "#6baed6", "^"), (1, G, "D")): b.plot(bs, [np.mean([e for e in L if e["base"] == x and e["ratio"] == r][0]["acc"]) for x in bs], color=c, marker=m, ms=4, label="equal dose" if r == 1 else f"ratio {r}")
    b.set_xscale("log"); b.set_xlabel("electrons per pattern in the lower-dose label"); b.legend(loc="lower left", ncol=2); tag(a, "a", x=-.08); tag(b, "b", x=-.08); save(f, "meaningless")
@fig
def per_scan():
    X = [J("exp5_7"), J("exp5_7_s1"), J("exp5_7_s2")]; L = sorted(ROBUST, key=lambda d: -REC[d]) + sorted(FRG, key=lambda d: -REC[d]); H = np.array([[X[0]["simple"]["natural"][d]] + [x["CNN"]["natural"][d] for x in X] + [J("repeat")["dose_only"]["per"][d]] for d in L]); f = plt.figure(figsize=(W2, 2.95)); g = f.add_gridspec(1, 3, width_ratios=[1.35, .8, .8], wspace=.5); a = f.add_subplot(g[0]); im = a.imshow(H, cmap="RdYlBu", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(5), ["logistic", "CNN 1", "CNN 2", "CNN 3", "count\nonly"]); a.set_yticks(range(14), [nm(d) for d in L]); [t.set_color(B if d in ROBUST else O) for t, d in zip(a.get_yticklabels(), L)]; a.tick_params(length=0); [a.text(j, i, f"{H[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if H[i, j] < .15 or H[i, j] > .88 else INK) for i in range(14) for j in range(5)]; [s.set_visible(False) for s in a.spines.values()]; a.axhline(7.5, color="white", lw=2); a.set_title("share of patterns classified correctly"); tag(a, "a", x=-.42, y=1.02)
    n = lambda q: np.mean([np.mean([1 - x["CNN"][q][d] for x in X]) for d in ROBUST]); t = np.mean([x["CNN"]["natural"][d] for x in X for d in FRG]); r = np.mean([x["CNN"]["removal"][d]["1000"] for x in X for d in ROBUST])
    for k, (M, ti, yl) in enumerate(((np.array([[1 - n("natural"), n("natural")], [1 - t, t]]), "as recorded", ("robust", "beam-\nsensitive")), (np.array([[1 - r, r], [1 - t, t]]), "robust cut to 1000 e$^-$", ("robust,\n1000 e$^-$", "beam-\nsensitive")))):
        x = f.add_subplot(g[k + 1]); x.imshow(M, cmap="Blues", vmin=0, vmax=1.15); x.set_xticks([0, 1], ["robust", "beam-\nsensitive"]); x.set_yticks([0, 1], yl); x.tick_params(length=0); [x.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9, color="white" if M[i, j] > .6 else INK) for i in (0, 1) for j in (0, 1)]; x.set_xlabel("called by the CNN"); x.set_ylabel("recorded material") if k == 0 else None; x.set_title(ti); [s.set_visible(False) for s in x.spines.values()]; tag(x, "bc"[k], x=-.1)
    print("confusion", n("natural"), t, r); save(f, "per_scan")
@fig
def removal():
    X = [J("exp5_7"), J("exp5_7_s1"), J("exp5_7_s2")]; LV = ["30000", "10000", "3000", "1000", "300", "90"]; f, a = plt.subplots(figsize=(W1, 2.35)); M = []
    for d in ROBUST:
        xs = [REC[d] * .9] + [int(N) for N in LV if N in X[0]["CNN"]["removal"][d]]; ys = [1 - np.mean([x["CNN"]["natural"][d] for x in X])] + [np.mean([x["CNN"]["removal"][d][N] for x in X]) for N in LV if N in X[0]["CNN"]["removal"][d]]; a.plot(xs, ys, color=B, alpha=.45, lw=1); a.scatter(xs[0], ys[0], s=16, color=B, zorder=3); M.append([np.mean([x["CNN"]["removal"][d][N] for x in X]) for N in LV[2:]])
    a.plot([int(N) for N in LV[2:]], np.mean(M, 0), color=INK, lw=1.8, label="mean of 8 scans"); a.scatter([], [], s=16, color=B, label="90 % of recorded"); a.set_xscale("log"); a.invert_xaxis(); a.set_ylim(-.03, 1.05); a.set_xlabel("electrons per pattern (fewer to the right)"); a.set_ylabel("called beam-sensitive"); a.legend(loc="center right", bbox_to_anchor=(1, .4)); save(f, "removal")
@fig
def preprocessing():
    from scipy.ndimage import gaussian_filter; src = open("code/exp4.py").read().split("class CNN")[0].replace("from lib import *;", ""); ns = dict(lib.__dict__); ns.update(np=np); exec(src, ns); NO = ns["NORM"]; nms = list(NO); lo, hi = series("La3Ni2O7", [2000, 1000], idx=4)[0][1:][::-1]; f = plt.figure(figsize=(W2, 4.35)); g = f.add_gridspec(2, 1, height_ratios=[1, 1.75], hspace=.2); a = g[0].subgridspec(2, 10, wspace=.06, hspace=.06)
    sh = ["raw counts", "divide\nby total", "divide\nby maximum", "z-score", "log, scaled\nto maximum", "square\nroot", "clip\n1\u201399 %", "median\n3 \u00d7 3", "Gaussian\nblur", "bin\n4 \u00d7 4"]
    for k, n in enumerate(nms):
        P = [np.where(MASK, NO[n](np.nan_to_num(q)[None])[0], np.nan) for q in (lo, hi)]; lim = np.nanpercentile(np.stack(P), [1 if n == "z-score" else 0, 99.5])
        for r in (0, 1):
            ax = f.add_subplot(a[r, k]); pic(ax, P[r], vmax=lim[1], vmin=lim[0]); ax.set_title(sh[k], fontsize=6.6) if r == 0 else None; ax.set_ylabel(("1000 e$^-$", "2000 e$^-$")[r]) if k == 0 else None
            if r == 0 and k == 0: tag(ax, "a", y=1.1, x=-.12)
    ax = f.add_subplot(g[1]); Q = J("exp4_lr") + J("exp4_rf") + J("exp4_cnn"); w = .26
    for k, (m, c, t) in enumerate((("lr", B, "logistic regression"), ("rf", T, "random forest"), ("cnn", O, "CNN"))):
        v = {e["norm"]: np.mean(e["acc"]) for e in Q if e["model"] == m and e["mode"] == "tied"}; x = np.arange(10) + (k - 1) * w; ax.bar(x, [v[n] for n in nms], w * .92, color=c, label=t); [ax.text(i, v[n] + .015, f"{v[n]:.2f}", ha="center", fontsize=5.6, color=INK, rotation=90, va="bottom") for i, n in zip(x, nms)]
    ax.axhline(.5, color=INK, lw=.7, ls=(0, (4, 3))); ax.set_xlim(-.5, 9.5); ax.set_ylim(0, 1.3); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_xticks(range(10), sh); ax.tick_params(axis="x", length=0); ax.set_ylabel("accuracy on unseen group"); ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.42, 1.06)); tag(ax, "b", x=-.03); save(f, "preprocessing")
@fig
def pretrained():
    z = np.load("results/exp13_inside.npz"); Z, do, ma = z["Z"], z["dose"], z["mat"]; pc = J("exp13_inside")["pc"]; f, ax = plt.subplots(1, 4, figsize=(W2, 2.15), gridspec_kw=dict(wspace=.42, width_ratios=[1, 1, .8, 1.25])); r = np.random.default_rng(0).permutation(len(Z))
    for N, c in ((1000, O), (2000, B)): m = do == N; ax[0].scatter(Z[m, 0], Z[m, 1], s=3, color=c, alpha=.6, lw=0, label=f"{N} e$^-$")
    pal = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]; ax[1].scatter(Z[r, 0], Z[r, 1], s=3, c=[pal[i] for i in ma[r]], alpha=.6, lw=0); ax[0].legend(markerscale=3, handletextpad=.1, loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.0), columnspacing=.6); y = Z[:, 1]; ax[0].set_ylim(y.min() * 1.05, y.max() * 1.35)
    ax[0].set_title("coloured by dose"); ax[1].set_title("coloured by material"); [(a.set_xlabel("component 1"), a.set_ylabel("component 2", labelpad=1), a.set_xticks([]), a.set_yticks([])) for a in ax[:2]]
    x = np.arange(4); ax[2].bar(x - .2, [p["by_dose"] for p in pc[:4]], .38, color=O, label="dose"); ax[2].bar(x + .2, [p["by_material"] for p in pc[:4]], .38, color=B, label="material"); ax[2].set_xticks(x, [f"{i + 1}\n{100 * p['variance']:.0f} %" for i, p in enumerate(pc[:4])], fontsize=6.2); ax[2].set_xlabel("component, share of variance"); ax[2].set_ylabel("explained by"); ax[2].set_ylim(0, 1); ax[2].legend()
    q = [J("exp10_" + k) for k in ("resnet18", "convnext", "dinov2")]; ft = J("exp10_finetune"); g = lambda k: float(np.mean([a for r_ in ft if k in r_ for a in r_[k]])); V = [[np.mean(e["tied"]), np.mean(e["equal"]), np.mean(e["swapped"])] for e in q] + [[g("tied"), g("equal"), g("swapped")]]
    for k, (c, l) in enumerate(((B, "usual"), (G, "equal"), (O, "swapped"))): ax[3].bar(np.arange(4) + (k - 1) * .27, [v[k] for v in V], .25, color=c, label=l)
    ax[3].set_xticks(range(4), ["ResNet\n-18", "Conv-\nNeXt", "DINO\nv2", "ResNet\ntrained"], fontsize=6.2); ax[3].set_ylim(0, 1.3); ax[3].set_yticks([0, .5, 1]); ax[3].set_ylabel("accuracy on unseen group"); ax[3].legend(ncol=3, loc="upper center", columnspacing=.6, handlelength=.9, handletextpad=.3, bbox_to_anchor=(.5, 1.04), fontsize=6.5); [tag(a, t, x=-.12) for a, t in zip(ax, "abcd")]; print(V); save(f, "pretrained")
@fig
def matching():
    Z = [e for e in J("exp6") if e["model"] == "network"]; tr = ["dose tied to label (5:1)", "matched dose", "random low dose", "ideal: all at high dose"]; te = [("usual doses", B, "usual doses"), ("equal, low", G, "both classes at 1000 e$^-$"), ("equal, high", T, "both classes at 5000 e$^-$"), ("swapped doses", O, "doses swapped")]; f, a = plt.subplots(figsize=(W2, 2.2)); W = .2
    for k, (t, c, l) in enumerate(te):
        for i, r in enumerate(tr): v = [np.mean([e["acc"] for e in Z if e["train"] == r and e["test"] == t and e["direction"] == d]) for d in "AB"]; x = i + (k - 1.5) * W; a.bar(x, np.mean(v), W * .92, color=c, label=l if i == 0 else None); a.plot([x, x], v, color=INK, lw=.8); a.text(x, max(v) + .025, f"{np.mean(v):.2f}", ha="center", fontsize=6.5); print(r, t, round(float(np.mean(v)), 3))
    a.axhline(.5, color=INK, lw=.7, ls=(0, (4, 3))); a.set_xticks(range(4), ["dose tied to class\n(5000 / 1000 e$^-$)", "matched, 1000 e$^-$", "random,\n300\u20131000 e$^-$", "matched, 5000 e$^-$"]); a.set_xlabel("dose used in training"); a.set_ylabel("accuracy on unseen groups"); a.set_ylim(0, 1.32); a.set_yticks([0, .25, .5, .75, 1]); a.tick_params(axis="x", length=0); a.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.05)); save(f, "matching")
@fig
def silicon():
    f = plt.figure(figsize=(W2, 4.3)); g = f.add_gridspec(2, 1, height_ratios=[1, 1.05], hspace=.32); a = g[0].subgridspec(1, 5, wspace=.14)
    for k, (key, t) in enumerate((("Si1", "1 ms"), ("Si10", "10 ms"))):
        q = IM[key + "|outer"] / IM[key + "|total"]; x = f.add_subplot(a[k]); pic(x, q, vmin=np.percentile(q, 1), vmax=np.percentile(q, 99.5), cmap="gray"); x.set_title(f"scan image, {t}"); (x.plot([84, 114], [118, 118], color="white", lw=2), x.text(99, 113, "30 nm", color="white", ha="center", fontsize=6.5)) if k == 0 else None; tag(x, "a", x=-.03, y=1.03) if k == 0 else None
    c = [63, 63]; mx = None
    for k, t in enumerate((1, 10)):
        q = IM[f"wedge|a1p6|{t}"][3]; q = np.pad(q, ((0, 2), (0, 0)), constant_values=np.nan)[:126, 1:127]; q = q * (10 if t == 1 else 1); x = f.add_subplot(a[2 + k]); v = np.log10(q + 10); pic(x, v, vmin=1, vmax=5); x.set_title(f"one pattern, {t} ms"); x.add_patch(plt.Rectangle((92, 6), 28, 28, fill=False, ec="white", lw=.8)); tag(x, "b", x=0.02, y=1.03) if k == 0 else None
    s = a[4].subgridspec(2, 1, hspace=.12)
    for k, t in enumerate((1, 10)): q = IM[f"wedge|a1p6|{t}"][3][6:34, 93:121] * (10 if t == 1 else 1); x = f.add_subplot(s[k]); pic(x, q, vmax=np.percentile(IM["wedge|a1p6|10"][3][6:34, 93:121], 99.5) * 1.3); x.set_ylabel(f"{t} ms"); x.set_title("outer part") if k == 0 else None
    b = g[1].subgridspec(1, 2, wspace=.45, width_ratios=[1, 1.1]); N8 = [J(f"exp8_net{i}") for i in (0, 1, 2)] ; L8 = J("exp8_logistic"); x = f.add_subplot(b[0]); rg = np.random.default_rng(0)
    for m, (src, off) in enumerate((([L8], 0), (N8, 2.4))):
        for i, (k, col) in enumerate((("usual", B), ("swapped", O))): v = [q[k] for n in src for q in n["8a"] if k in q]; x.scatter(off + i + rg.uniform(-.16, .16, len(v)), v, s=9, color=col, alpha=.6, lw=0); x.plot([off + i - .28, off + i + .28], [np.mean(v)] * 2, color=INK, lw=1.6); x.text(off + i + .33, np.mean(v), f"{np.mean(v):.2f}", va="center", fontsize=7)
    x.axhline(.5, color=G, lw=.7, ls=(0, (4, 3))); x.set_xlim(-.5, 4.1); x.set_ylim(-.03, 1.05); x.set_xticks([0, 1, 2.4, 3.4], ["usual", "swapped"] * 2); x.text(.5, -.27, "logistic regression", ha="center", fontsize=7.5); x.text(2.9, -.27, "CNN", ha="center", fontsize=7.5); x.set_ylabel("accuracy at the other angle"); tag(x, "c", x=-.12)
    x = f.add_subplot(b[1]); ks = ["real 1 ms", "10 ms, 90% removed", "real 10 ms", "ten 1 ms frames added"]
    for i, k in enumerate(ks): v = [q[k] for n in N8 for q in n["8b"]]; x.barh(3 - i, np.mean(v), .62, color=[B, "#a6c8e4", O, "#f6c39a"][i]); x.scatter(v, [3 - i] * len(v), s=6, color=INK, zorder=3); x.text(1.04, 3 - i, f"{np.mean(v):.2f}", va="center", fontsize=7)
    x.set_yticks([3, 2, 1, 0], ["1 ms, recorded", "10 ms, 90 % of\nelectrons removed", "10 ms, recorded", "ten 1 ms patterns\nadded"]); x.set_xlim(0, 1.02); x.set_xlabel("share called \u201c10 ms\u201d by the CNN"); tag(x, "d", x=-.36); save(f, "silicon")
def otsu(key): src = open("code/exp12.py").read(); a = src.index("def specimen"); b = src.index("def read_on"); ns = dict(np=np); exec(src[a:b], ns); return ns["specimen"]({"Au": "You2025_Au", "Gd2O3": "You2025_Gd2O3"}[key])
@fig
def newlab():
    import h5py, hdf5plugin; Z = J("exp12_on"); Z9 = J("exp9"); f = plt.figure(figsize=(W2, 5.25)); g = f.add_gridspec(3, 1, height_ratios=[1, 1, 1.35], hspace=.3)
    for r, (d, fn, ks) in enumerate((("Gd2O3", "You2025_Gd2O3", (1, 4, 16, 100)), ("Au", "You2025_Au_lowdose", (1, 2, 4, 16)))):
        a = g[r].subgridspec(1, 6, wspace=.07); q = IM[d + "|outer"]; x = f.add_subplot(a[0]); pic(x, q, vmin=np.percentile(q, 1), vmax=np.percentile(q, 99.5), cmap="gray"); M = otsu(d); x.contour(M, [.5], colors=[O], linewidths=.8); x.set_title(nm(d) + ", scan image"); tag(x, "ab"[r], x=-.04, y=1.03); x = f.add_subplot(a[1]); pic(x, np.sqrt(crop(IM[d + "|mean"], IM[d + "|c"], 1.5))); x.set_title("average pattern"); ys, xs = np.nonzero(M); rg = np.random.default_rng(2)
        from scipy.ndimage import binary_erosion; ys, xs = np.nonzero(binary_erosion(M, iterations=20)); i = rg.integers(len(ys)); y0, x0 = ys[i], xs[i]
        with h5py.File(f"{os.environ.get('DATA', 'data')}/{fn}.h5") as h: D_ = h["data"][y0:y0 + 10, x0:x0 + 10].astype(np.float32)
        for j, k in enumerate(ks): w = int(np.ceil(np.sqrt(k))); p = D_[:w, :w].reshape(-1, *D_.shape[2:])[:k].sum(0); x = f.add_subplot(a[2 + j]); pic(x, np.sqrt(crop(p, IM[d + "|c"], 1.5))); x.set_title("one pattern" if k == 1 else f"{k} added"); x.text(.03, .03, num(r3(p.sum())), transform=x.transAxes, color="white", fontsize=6.3)
    b = g[2].subgridspec(1, 3, wspace=.38); K = {"Au": ("1", "2", "3", "4", "6", "9", "16"), "Gd2O3": ("1", "2", "4", "6", "9", "16", "36", "100", "169")}; ax = [f.add_subplot(b[i]) for i in range(3)]
    for n, c, m in (("MIL-101", T, "o"), ("UiO-66", "#7570b3", "s")): kk = [1, 2, 3, 4, 6, 9, 16]; ax[0].plot([Z9["electrons"][f"{n}|{k}"] for k in kk], [np.mean([r["high"][f"{n}|{k}"] for r in Z9["runs"] if r["model"] == "network"]) for k in kk], color=c, marker=m, ms=3.5, label=n)
    ax[0].axvspan(1000, 2000, color="#ececec", zorder=0, lw=0); ax[0].legend(loc="lower right", handlelength=1.2); ax[0].set_xlim(280, 12000)
    for n, c, m in (("Gd2O3", B, "o"), ("Au", O, "D")):
        x = [Z["counts"][f"{n}|{k}"] for k in K[n]]
        for a_, key in ((ax[1], "a"), (ax[2], "b")): v = np.array([[r["share"][f"{n}|{k}"] for k in K[n]] for r in Z[key] if r["model"] == "network" and f"{n}|1" in r["share"]]); a_.fill_between(x, v.min(0), v.max(0), color=c, alpha=.16, lw=0); a_.plot(x, v.mean(0), color=c, marker=m, ms=3.5, label=nm(n)); a_.scatter(x[0], v.mean(0)[0], s=48, facecolor="none", edgecolor=INK, lw=.9, zorder=5, label="as recorded" if n == "Au" else None)
    for a_, t, y in zip(ax, ("meaningless labels", "meaningless labels", "robust or beam-sensitive?"), ("called the high-dose class", "called the high-dose class", "called beam-sensitive")): a_.set_xscale("log"); a_.set_ylim(-.04, 1.06); a_.set_xlabel("recorded counts per pattern"); a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a_.set_ylabel(y); a_.set_title(t)
    ax[2].legend(loc="lower left", handlelength=1.2); [tag(a_, t, x=-.14) for a_, t in zip(ax, "cde")]; save(f, "newlab")
@fig
def labelings():
    E = J("exp1_3"); f, ax = plt.subplots(1, 4, figsize=(W2, 3.9), gridspec_kw=dict(wspace=.08))
    cs = [c for c in itertools.combinations(range(8), 4) if 0 in c]
    for a, (r, key, t) in zip(ax, ((1, "per_lab", "equal dose"), (1.1, "per_lab", "ratio 1.1"), (1.2, "per_lab", "ratio 1.2"), (2, "per_lab", "ratio 2"))):
        H = np.full((35, 8), np.nan)
        for e in E:
            if e["ratio"] == r: H[e["split"]] = np.asarray(e[key], float)[:8]
        im = a.imshow(H, cmap="RdYlBu", vmin=0, vmax=1, aspect="auto"); [a.text(i, k, "\u25cf", ha="center", va="center", fontsize=3, color=INK) for k, c in enumerate(cs) for i in c]; a.set_title(t + f", mean {np.nanmean(H):.2f}"); a.set_xticks(range(8), [nm(d).replace(" (Merlin)", "$^a$").replace(" (EMPAD)", "$^b$").replace("/CaF$_2$", "") for d in ROBUST], rotation=90); a.set_yticks([0, 9, 19, 34], [1, 10, 20, 35] if a is ax[0] else []); a.tick_params(length=0)
    ax[0].set_ylabel("labelling"); cb = f.colorbar(im, ax=ax, fraction=.018, pad=.015); cb.set_label("accuracy when the scan's group is unseen"); cb.outline.set_visible(False); save(f, "labelings")
@fig
def weights():
    D_ = J("exp13_inside"); W, W0 = np.abs(D_["weights"]), np.abs(D_["weights_equal"]); f, a = plt.subplots(figsize=(W2, 1.9)); x = np.arange(38); a.bar(x, W.mean(0), .8, color=[B] * 12 + [O] * 10 + [T] * 16); a.scatter(x, W0.mean(0), s=8, color=INK, zorder=3, label="equal dose"); [a.bar(0, 0, color=c, label=l) for c, l in ((B, "mean in ring"), (O, "spread in ring"), (T, "angular harmonics"))]
    a.set_xticks([0, 10.4, 12.6, 20.6, 22.3, 29, 30, 37], ["centre", "edge", "centre", "edge", "1", "8", "1", "8"]); [a.text(q, -.27, t, transform=a.get_xaxis_transform(), ha="center") for q, t in ((5.5, "ring"), (16.5, "ring"), (25.5, "order, inner zone"), (33.5, "order, outer zone"))]; a.set_ylabel("mean absolute weight"); a.legend(ncol=4, loc="upper left"); a.set_xlim(-.7, 37.7); a.set_ylim(0, a.get_ylim()[1] * 1.15); s = W.mean(0); print("share of weight: mean/spread/harmonics", s[:12].sum() / s.sum(), s[12:22].sum() / s.sum(), s[22:].sum() / s.sum()); save(f, "weights")
for n, f_ in FIG.items():
    if not ONLY or n in ONLY: f_()
