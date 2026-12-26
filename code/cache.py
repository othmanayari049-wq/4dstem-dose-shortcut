"""Read each published scan once; keep integer electron patterns cropped to the bright-field disk, on a pixel grid of radius ~20-45 px.
Usage: cache.py <hub data dir> <pilot data dir> <out dir>"""
import sys, os, json, numpy as np, h5py, hdf5plugin
sys.path.insert(0, os.path.dirname(__file__)); from geometry import disk, HALF
# name: (group, lab, detector, class note, electrons per stored unit, frames summed per sample, files)
D = {
 "STO-Merlin":  ("SrTiO3", "Strauch",  "Merlin",   "robust", 1, 1, ["Strauch2021_STO"]),
 "STO-EMPAD":   ("SrTiO3", "Sadri",    "EMPAD",    "robust", 1, 1, ["Sadri2024_STO_highmag_hd", "Sadri2024_STO_lowmag_highangle_hd"]),
 "NaNbO3":      ("NaNbO3", "Harikrishnan", "EMPAD","robust", 1, 1, ["Harikrishnan2025_NNO_fig_4b"]),
 "La3Ni2O7":    ("La3Ni2O7", "Dong",   "K3",       "robust", 1, 1, ["Dong2024_La3Ni2O7_region01", "Dong2024_La3Ni2O7_region02"]),
 "Si":          ("Si", "Kang",         "K3",       "robust", 1, 1, ["Kang2025_polySi"]),
 "Diamond":     ("C", "Chen",          "K3",       "robust", 1, 1, ["Chen2025_NVdiamond_fig_3", "Chen2025_NVdiamond_fig_4"]),
 "PdH-500k":    ("PdH", "Shi",         "EMPAD",    "robust", 1/3262, 1, ["Shi2025_PdH_non_superlattice_500k"]),
 "PdH-200k":    ("PdH", "Shi",         "EMPAD",    "robust", 1/3262, 1, ["Shi2025_PdH_superlattice_200k"]),
 "SrYbF5":      ("SrYbF5", "Ribet",    "4D Camera","robust", 1, 1, ["Ribet2024_UCNP_pristine", "Ribet2024_UCNP_defect"]),
 "Au":          ("Au", "Mills",        "K2",       "robust", None, 1, ["MillsZeltmann2022_AlAu__au_beforeHT"]),
 "PdCuSi":      ("PdCuSi", "Riechers", "ELA",      "robust", 1, 1, ["Riechers2026_PdCuSi_FQ_locC_scan2", "Riechers2026_PdCuSi_SQ_locA_scan3"]),
 "MOSS-6":      ("MOF", "Li",          "EMPAD",    "fragile", 1/578, 16, ["Li2025_MOF_fig3_moss6"]),
 "Zr-BTB":      ("MOF", "Li",          "EMPAD",    "fragile", 1/578, 16, ["Li2025_MOF_fig2_zrbtb"]),
 "MIL-101":     ("MOF", "Zhang",       "Merlin",   "fragile", 1, 16, ["Zhang2025_SAEP_mil101"]),
 "UiO-66":      ("MOF", "Zhang",       "Merlin",   "fragile", 1, 16, ["Zhang2025_SAEP_uio66_first"]),
 "Zeolite-Beta":("zeolite", "Zhang",   "Merlin",   "fragile", 1, 16, ["Zhang2025_SAEP_beta"]),
 "Apoferritin": ("protein", "Kucukoglu","ELA",     "fragile", 1, 16, ["Kucukoglu2024_apoF_pos_11", "Kucukoglu2024_apoF_pos_50", "Kucukoglu2024_apoF_pos_80"]),
 "MAPbI3":      ("MAPbI3", "Yuan",     "Timepix3", "fragile", 1, 1024, ["Yuan2025_MAPbI3_fig3_scan0", "Yuan2025_MAPbI3_fig3_scan1"]),
 "STO-Merlin-p64": ("SrTiO3", "Strauch", "Merlin", "robust", 1, 64, ["Strauch2021_STO"]), "STO-EMPAD-p64": ("SrTiO3", "Sadri", "EMPAD", "robust", 1, 64, ["Sadri2024_STO_highmag_hd", "Sadri2024_STO_lowmag_highangle_hd"]),
 "MOSS-6-p64": ("MOF", "Li", "EMPAD", "fragile", 1/578, 64, ["Li2025_MOF_fig3_moss6"]), "Zr-BTB-p64": ("MOF", "Li", "EMPAD", "fragile", 1/578, 64, ["Li2025_MOF_fig2_zrbtb"]),
 "MIL-101-p64": ("MOF", "Zhang", "Merlin", "fragile", 1, 64, ["Zhang2025_SAEP_mil101"]), "UiO-66-p64": ("MOF", "Zhang", "Merlin", "fragile", 1, 64, ["Zhang2025_SAEP_uio66_first"]),
 "PBTTT":       ("polymer", "Balhorn", "CCD",      "fragile", None, 16, ["Balhorn2022_PBTTT"]),
}
def read(path, n, pool, scale, rng):
    with h5py.File(path, "r") as f:
        d = f["data"]; g = f["gain"][()] if "gain" in f else None; ny, nx, ky, kx = d.shape; w = int(np.ceil(np.sqrt(pool)))
        w = max(w, 1); y0, x0 = rng.integers(0, ny - w + 1, n), rng.integers(0, nx - w + 1, n); q = np.arange(w * w)[:pool]
        Y, X = y0[:, None] + q // w, x0[:, None] + q % w; P = np.zeros((n, ky, kx), np.float32)
        for r in np.unique(Y):
            gi, j = np.nonzero(Y == r); xs = X[gi, j]; row = d[r].astype(np.float32); np.add.at(P, gi, row[xs])
    return P * (scale or 1), y0 / ny
def main(hub, pilot, out, n=384):
    meta = {}; only = sys.argv[4:] 
    for name, (mat, lab, det, cl, sc, pool, files) in D.items():
        o = os.path.join(out, name + ".npz")
        if (only and name not in only) or os.path.exists(o): continue
        rng = np.random.default_rng(sum(map(ord, name))); parts = []
        for s, fn in enumerate(files):
            p = os.path.join(hub, fn + ".h5"); p = p if os.path.exists(p) else os.path.join(pilot, fn + ".h5")
            P, pos = read(p, n // len(files), pool, sc, rng); neg = float((P < 0).mean()); m = np.clip(P, 0, None).mean(0)
            b = 1
            while disk(m)[2] / b > 45: b *= 2
            if b > 1: k = P.shape[1] // b * b; P = P[:, :k, :k].reshape(len(P), k // b, b, k // b, b).sum((2, 4))
            P = np.clip(np.rint(P), 0, None); c = disk(P.mean(0)); R = c[2]; h = int(np.ceil(HALF * R * 1.1)) + 1; cy, cx = int(round(c[0])), int(round(c[1]))
            pad = np.pad(P, ((0, 0), (h, h), (h, h))); C = pad[:, cy:cy + 2 * h + 1, cx:cx + 2 * h + 1].astype(np.int32)
            yy, xx = np.mgrid[:2 * h + 1, :2 * h + 1]; c2 = (h + c[0] - cy, h + c[1] - cx, R); inn = np.hypot(yy - c2[0], xx - c2[1]) < HALF * R
            tot = C[:, inn].sum(1); parts.append((C, c2, pos)); print(f"{name:13s}{fn[:34]:35s} bin{b} R={R:6.2f} centre={c[0]:.1f},{c[1]:.1f} electrons/sample in crop: median {np.median(tot):.0f} min {tot.min():.0f}  neg {neg:.3f}", flush=True)
        np.savez_compressed(o, n=len(parts), meta=json.dumps(dict(name=name, material=mat, lab=lab, detector=det, cls=cl, pool=pool)), **{f"P{i}": p[0] for i, p in enumerate(parts)}, **{f"c{i}": np.array(p[1]) for i, p in enumerate(parts)}, **{f"pos{i}": p[2] for i, p in enumerate(parts)})
if __name__ == "__main__": main(*sys.argv[1:4])
