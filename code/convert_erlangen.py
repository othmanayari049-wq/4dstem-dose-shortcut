"""Put the Erlangen scans (Zenodo 18008901, CC BY 4.0) in the layout cache.py reads. Usage: convert_erlangen.py <mirror dir> <hub data dir>"""
import sys, numpy as np, h5py, hdf5plugin
src, out = sys.argv[1:3]
with h5py.File(f"{out}/You2025_Au_lowdose.h5", "w") as o:          # 512 x 512 scan stored as two runs of frames; written row by row to save memory
    d = o.create_dataset("data", (512, 512, 96, 96), "uint16", chunks=(1, 64, 96, 96), compression="lzf")
    F = [h5py.File(f"{src}/Au30mrad-lowdose_0002_data_00000{k}.h5") for k in (1, 2)]; X = [f["entry/data/data"] for f in F]; n0 = len(X[0])
    for y in range(512):
        i, j = y * 512, (y + 1) * 512; x = np.concatenate([X[0][i:min(j, n0)], X[1][max(i - n0, 0):max(j - n0, 0)]]); x[x > 60000] = 0; d[y] = x
a = np.load(f"{src}/fig1_gd2o3.npy", mmap_mode="r", allow_pickle=False)
with h5py.File(f"{out}/You2025_Gd2O3.h5", "w") as o:
    d = o.create_dataset("data", a.shape, "uint16", chunks=(1, 64, *a.shape[2:]), compression="lzf")
    for y in range(a.shape[0]): d[y] = a[y]
# fig2_co3o4.npy and fig2_carbon.npy are simulated according to the paper and are not used
