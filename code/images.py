"""Real images for the figures: single and average recorded patterns on the full detector, and virtual images of scans. Usage: images.py <hub data> <pilot data>"""
import sys, os, numpy as np, h5py, hdf5plugin; sys.path.insert(0, os.path.dirname(__file__)); from cache import D, read; from geometry import disk
hub, pilot = sys.argv[1:3]; pth = lambda fn: next(p for p in (f"{hub}/{fn}.h5", f"{pilot}/{fn}.h5") if os.path.exists(p)); o = {}
N = ["NaNbO3", "La3Ni2O7", "Si", "PdH-500k", "STO-Merlin", "Diamond", "STO-EMPAD", "SrYbF5", "Apoferritin", "Zeolite-Beta", "MIL-101", "UiO-66", "Zr-BTB", "MOSS-6"]
for n in N + ["Au", "Gd2O3"]:
    fn, sc = ({"Au": "You2025_Au_lowdose", "Gd2O3": "You2025_Gd2O3"}[n], 1) if n in ("Au", "Gd2O3") else (D[n][6][0], D[n][4]); r = np.random.default_rng(5); P, _ = read(pth(fn), 300, 1, sc, r); P = np.clip(P, 0, None); T = P.sum((1, 2)); P = P[T > .5 * np.median(T)]
    m = P.mean(0) if n not in ("MOSS-6", "Zr-BTB", "Gd2O3", "MIL-101", "UiO-66") else np.clip(read(pth(fn), 1500, 1, sc, np.random.default_rng(6))[0], 0, None).mean(0); c = disk(np.mean(read(pth(fn), 200, 16, sc, np.random.default_rng(7))[0].clip(0), 0)); b = 1
    while c[2] / b > 64: b *= 2
    k = m.shape[0] // b * b, m.shape[1] // b * b; f = lambda q: q[:k[0], :k[1]].reshape(k[0] // b, b, k[1] // b, b).sum((1, 3)); o[n + "|one"], o[n + "|mean"], o[n + "|c"] = np.stack([f(np.rint(P[i])) for i in range(6)]).astype(np.float32), f(m).astype(np.float32), np.array([(c[0] + .5) / b - .5, (c[1] + .5) / b - .5, c[2] / b]); print(n, m.shape, "bin", b, "R %.1f" % (c[2] / b), "single-frame total", int(np.median(T)), flush=True)
def virtual(fn, lo, hi, rows=None, step=1):
    with h5py.File(pth(fn)) as f:
        d = f["data"]; m = np.mean([d[y][::7].mean(0) for y in range(0, d.shape[0], max(1, d.shape[0] // 24))], 0); q = m.copy(); q = q[:126] if "KP2025" in fn else q
        if "KP2025" in fn: t = q > .5 * q.max(); Y, X = np.mgrid[:q.shape[0], :q.shape[1]]; c = ((Y * t).sum() / t.sum(), (X * t).sum() / t.sum(), np.sqrt(t.sum() / np.pi))
        else: c = disk(q)
        Y, X = np.mgrid[:q.shape[0], :q.shape[1]]; r = np.hypot(Y - c[0], X - c[1]) / c[2]; w = (r >= lo) & (r < hi); B = np.zeros((d.shape[0], d.shape[1])); A = B.copy()
        for y in range(d.shape[0]): e = d[y][:, :q.shape[0]].astype(np.float32); B[y] = e[:, w].sum(1); A[y] = e.sum((1, 2))
    return B, A, c
for key, fn, lo, hi in (("Gd2O3", "You2025_Gd2O3", 1.02, 9), ("Au", "You2025_Au_lowdose", 1.02, 9), ("Si1", "KP2025_cepstral_SiGe_a1p6_1ms", 2, 9), ("Si10", "KP2025_cepstral_SiGe_a1p6_10ms", 2, 9), ("Si1b", "KP2025_cepstral_SiGe_a3_1ms", 2, 9), ("Si10b", "KP2025_cepstral_SiGe_a3_10ms", 2, 9)):
    B, A, c = virtual(fn, lo, hi); o[key + "|outer"], o[key + "|total"] = B.astype(np.float32), A.astype(np.float32); print(key, B.shape, "disk", np.round(c, 1), "outer share %.3f" % (B.sum() / A.sum()), flush=True)
for a in ("a1p6", "a3"):
    for t in (1, 10):
        with h5py.File(pth(f"KP2025_cepstral_SiGe_{a}_{t}ms")) as f: q = np.clip(np.rint(f["data"][80][60:70, :126] / 578.), 0, None); o[f"wedge|{a}|{t}"] = q.astype(np.float32)
np.savez_compressed("results/images.npz", **o)
