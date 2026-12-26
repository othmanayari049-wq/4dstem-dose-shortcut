# Data
This repository holds no raw scans. All of them were published by other groups, and please cite those groups if you use their data.

## Scans from the public collection
Get them with `python3 code/download_data.py data` (25 files, about 19 GB). Each file is checked against a SHA-256 sum. The files come from the collection [philipp-pelz/public-4dstem](https://huggingface.co/datasets/philipp-pelz/public-4dstem); the original records are listed here.

| Material | Files start with | Original record | Licence |
|---|---|---|---|
| SrTiO3 (Merlin) | `Strauch2021_STO` | [Zenodo 5113449](https://zenodo.org/records/5113449) | CC BY 4.0 |
| SrTiO3 (EMPAD) | `Sadri2024_STO` | [Monash 25815436](https://doi.org/10.26180/25815436) | CC0 1.0 |
| NaNbO3 | `Harikrishnan2025_NNO` | [Zenodo 14954707](https://zenodo.org/records/14954707) | CC BY 4.0 |
| La3Ni2O7 | `Dong2024_La3Ni2O7` | [Zenodo 12807652](https://zenodo.org/records/12807652) | CC BY 4.0 |
| Si, polycrystalline | `Kang2025_polySi` | [Zenodo 15089477](https://zenodo.org/records/15089477) | CC BY 4.0 |
| Diamond | `Chen2025_NVdiamond` | [Zenodo 14913471](https://zenodo.org/records/14913471) | CC BY 4.0 |
| PdH | `Shi2025_PdH` | [Zenodo 21363131](https://zenodo.org/records/21363131) | CC BY 4.0 |
| SrYbF5/CaF2 | `Ribet2024_UCNP` | [Zenodo 10775819](https://zenodo.org/records/10775819) | CC BY 4.0 |
| MOSS-6, Zr-BTB | `Li2025_MOF` | [Zenodo 13958144](https://zenodo.org/records/13958144) | CC BY 4.0 |
| MIL-101, UiO-66, zeolite Beta | `Zhang2025_SAEP` | [Zenodo 17709147](https://zenodo.org/records/17709147), [15081556](https://zenodo.org/records/15081556) | CC BY 4.0 |
| Apoferritin | `Kucukoglu2024_apoF` | EMPIAR-12236 | CC0 1.0 |
| Si wedge, 1 ms and 10 ms | `KP2025_cepstral_SiGe` | [Zenodo 18065811](https://zenodo.org/records/18065811) | CC BY 4.0 |

The collection names the third scan NdNiO3. The deposited data belong to a paper on NaNbO3, and we use that name.

## Gd2O3 and gold (You et al. 2026)
These two are not in the collection. Source: [Zenodo 18008901](https://zenodo.org/records/18008901), CC BY 4.0. Put these files in a folder, for example `you2026/`:

| File | MD5 |
|---|---|
| `Au30mrad-lowdose_0002_data_000001.h5` | `3ce42ab9a1438d60f6e001188535ef36` |
| `Au30mrad-lowdose_0002_data_000002.h5` | `15e83c44260a2910d5c10af6989f912b` |
| `fig1_gd2o3.npy` | `a2c80d295889e55f15596e341ee84870` |

Then run `python3 code/convert_erlangen.py you2026 data`.

"Gold" comes from the file name only. The Co3O4 and carbon files of the same record are described as simulated and were not used.

## Derived data in this repository
The figures, `results/images.npz` and the pictures in `code/diagrams/` contain single patterns, average patterns and scan images made from the scans above. We cropped, binned, rescaled or thinned them. They stay under the licences of their sources. The MIT licence covers the code only.
