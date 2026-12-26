"""Download the published scans used in the paper (about 19 GB) and check each file. Usage: download_data.py <data dir>
Sources and licences: DATA.md. The two scans of You et al. are not in this list; DATA.md says how to get them."""
import hashlib, os, shutil, sys, urllib.request
BASE = "https://huggingface.co/datasets/philipp-pelz/public-4dstem/resolve/main/"
FILES = [   # path in the collection, bytes, sha256
    ("data/Strauch2021_STO/Strauch2021_STO.h5", 132751007, "3a0c3f8949d3c86d5c6434e1dcba55474ecc6342d8c37f295214e20de670f2b1"),
    ("data/Sadri2024_STO/Sadri2024_STO_highmag_hd.h5", 498613076, "771895ff9b22be3e708c76c9101973221a49e3e759f16be25886bb24d0c22525"),
    ("data/Sadri2024_STO/Sadri2024_STO_lowmag_highangle_hd.h5", 77257038, "014a7ce85a3d9ccbe4edf14d656dc4baf1f6027e6956b67d1345bcce9487ba92"),
    ("data/Harikrishnan2025_NNO/Harikrishnan2025_NNO_fig_4b.h5", 876001050, "c2313020fd8ea5fa21f1daa48a41c983076b912f58e1e53e694d6aedc5a34a12"),
    ("data/Dong2024_La3Ni2O7/Dong2024_La3Ni2O7_region01.h5", 191518649, "0054da36eb58374a17a24ae5c295f9295d428696de9a414b4ffb25acd425e904"),
    ("data/Dong2024_La3Ni2O7/Dong2024_La3Ni2O7_region02.h5", 189784539, "e66ab1523febbcaa4dae347ad017ed0b96d0cae93f29ac1c8dfdd896add4c43b"),
    ("data/Kang2025_polySi/Kang2025_polySi.h5", 390046216, "dc9a70a30810c99b8a0e8ac7d45a03d63cf9e0c2e1507f671f3e0a26c06396aa"),
    ("data/Chen2025_NVdiamond/Chen2025_NVdiamond_fig_3.h5", 93365058, "8f42b46ee4b1b016ec6d2539f169b86f885b621998ad2e7ab0d6c3170016d510"),
    ("data/Chen2025_NVdiamond/Chen2025_NVdiamond_fig_4.h5", 728694152, "a57a939ae5f6916d1df7dfd4f56f255fb7b6e0e73ae4b764f526e6718305922c"),
    ("data/Shi2025_PdH/Shi2025_PdH_non_superlattice_500k.h5", 1206356956, "bb0793ec37bc6004c5f14c61f9661427d3be23850596194727bc81fc2916e43f"),
    ("data/Shi2025_PdH/Shi2025_PdH_superlattice_200k.h5", 2627248241, "df6c1d275fc111313c455a668a8e19a8c0eae939b1f4628c4c8b6f1d2de7f9d2"),
    ("data/Ribet2024_UCNP/Ribet2024_UCNP_pristine.h5", 240405761, "610b66129205ed4a9e29ac1407d787287ec33d1f080db8d3e74ad4b71979b55c"),
    ("data/Ribet2024_UCNP/Ribet2024_UCNP_defect.h5", 266641255, "93b93c748f632755bdefbe13b11c9d7e361cb7ddde2f14dbc8cc2831bd0c436e"),
    ("data/Li2025_MOF/Li2025_MOF_fig3_moss6.h5", 3973058218, "0f4e134f3898953af2bdf87dc8469c02657768525e29171a7debfca33a67e6eb"),
    ("data/Li2025_MOF/Li2025_MOF_fig2_zrbtb.h5", 3983725468, "2278cdd4bb3ea400dd85d5f24c03a14431d71b186174174c574fe3836e37f3a6"),
    ("data/Zhang2025_SAEP/Zhang2025_SAEP_mil101.h5", 32066451, "f2cd4b29596ccaf0e1ecb40bdc43278a79d0b6cedab47affda62c36757c99aa6"),
    ("data/Zhang2025_SAEP/Zhang2025_SAEP_uio66_first.h5", 31344555, "644895cec0842b1b1932a8c3e6cb02ad47d85838897200466e1f3ce71abdfca6"),
    ("data/Zhang2025_SAEP/Zhang2025_SAEP_beta.h5", 199309008, "6e29735a02a8ba195de560a5383e8a2ed0cc015a196a14d53c3e2e410b127073"),
    ("data/Kucukoglu2024_apoF/Kucukoglu2024_apoF_pos_11.h5", 144570296, "7e270cd83411be52ba04c0294b6f21c107f08a562e6181e363ac04bb977e56ec"),
    ("data/Kucukoglu2024_apoF/Kucukoglu2024_apoF_pos_50.h5", 140064755, "e2ceca8e7fdc07913a3e88b219ed1feb26812510a0b68891aa132a2a72d087d1"),
    ("data/Kucukoglu2024_apoF/Kucukoglu2024_apoF_pos_80.h5", 144906866, "38caa26b921a75546e7d03e3db4c306d7e5c5216032006755962d280eff34a36"),
    ("data/KP2025_cepstral_SiGe/KP2025_cepstral_SiGe_a1p6_1ms.h5", 837291575, "15f880017aca8a502f7cd4880ab3184d3d7d8614f475b39438492c2999c4026e"),
    ("data/KP2025_cepstral_SiGe/KP2025_cepstral_SiGe_a1p6_10ms.h5", 735593641, "1dd550c32e414e797c246120452a8723c9a9df1ce7acb12ddf3998932550f19f"),
    ("data/KP2025_cepstral_SiGe/KP2025_cepstral_SiGe_a3_1ms.h5", 841024637, "23df77579ab235a25c8745dd22f3c66536f5298ec61054b7925d7104eaf12e35"),
    ("data/KP2025_cepstral_SiGe/KP2025_cepstral_SiGe_a3_10ms.h5", 745417837, "fede6a4ceb38dffac028fbcb824ee0f1481e28d9fb2086f32dbbd8b74083abb7"),
]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); bad = []
    for path, size, digest in FILES:
        o = os.path.join(out, os.path.basename(path))
        if not (os.path.exists(o) and os.path.getsize(o) == size):
            print("downloading", path, f"{size / 1e9:.2f} GB", flush=True)
            with urllib.request.urlopen(BASE + path) as r, open(o + ".part", "wb") as f: shutil.copyfileobj(r, f, 1 << 22)
            if sha(o + ".part") != digest: bad.append(path); print("CHECKSUM DIFFERS", path); continue
            os.replace(o + ".part", o)
        print("ok", o, flush=True)
    sys.exit(f"{len(bad)} files failed" if bad else 0)
