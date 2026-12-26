# Electron dose is a hidden shortcut in machine-learning classification of 4D-STEM diffraction patterns

Mohamed Othman Ayari, Department of Computer Science and Engineering, Qatar University ([ORCID 0009-0003-6565-630X](https://orcid.org/0009-0003-6565-630X))

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25653819.svg)](https://doi.org/10.5281/zenodo.25653819)

Code, results and figures of the study. The paper has not been peer reviewed yet.

Fragile materials are recorded with fewer electrons than robust ones. A classifier can therefore learn *how many electrons were used* instead of *what the material is*. The noise follows the same physics in every laboratory, so testing on another laboratory does not reveal the problem.

![Study design](figures/overview.png)

## Main results
Accuracy is always measured on a source group the model has never seen.

| Test | Result |
|---|---|
| Meaningless labels, equal dose | 0.39 |
| Meaningless labels, dose ratio 1.2 between the labels | 0.91, and 0.07 after the doses are swapped |
| Meaningless labels, dose ratio 2 | 1.00, and 0.00 after the swap |
| Same at ratio 2 with more electrons per pattern | fades: 0.97 at 3000, 0.69 at 10,000 |
| Total, maximum, log, square root, clipping, median filter | do not remove it (0.97 to 1.00) |
| ResNet-18, ConvNeXt-Tiny, DINOv2-S | 0.993 to 0.999, at most 0.003 after the swap |
| Silicon recorded at 1 ms and 10 ms (CNN) | 0.99, and 0.07 after the swap |
| Gd2O3 and gold recorded at low dose (polar network) | 99 to 100 % of patterns called beam-sensitive |
| Dose matched in training and testing | shortcut gone, accuracy 0.59 at 1000 and 0.74 at 5000 electrons |

Results that were weaker or went against our predictions are in [NOTES.md](NOTES.md).

## What is here
| Path | Content |
|---|---|
| `PROTOCOL.md` | The plan and predictions, with the date of each addition |
| `NOTES.md` | Corrections, limits, and what did not come out as predicted |
| `DATA.md` | Source and licence of every scan |
| `code/` | All code; `code/diagrams/` holds the LaTeX source of Figs. 1 and 4 |
| `results/` | Raw numbers of every run; `results/SUMMARY.txt` lists the values used in the paper |
| `figures/` | All figures as PDF and PNG |
| `run_all.sh` | Every command, in order |

## Run it
Made with Python 3.13 on two CPU cores, without a GPU.

```bash
pip install -r requirements.txt

# read the saved numbers again, no download needed
python3 code/summary.py

# repeat the whole study: about 19 GB of downloads and several hours
python3 code/download_data.py data
./run_all.sh
```

Run every command from the top folder. The Gd2O3 and gold scans need one extra step, described in [DATA.md](DATA.md). `code/figures_paper.py` needs the prepared scans, because some figures show recorded patterns.

| Script | Section of the study |
|---|---|
| `cache.py`, `geometry.py`, `lib.py` | reading the scans, the common grid, electron removal |
| `exp1_3.py`, `exp2b.py`, `repeat.py` | meaningless labels, dose ratios, swap, repeats |
| `recheck.py` | the main result again with separate code |
| `exp4.py` | preprocessing and model types |
| `exp5_7.py` | robust against beam-sensitive materials, electron removal, the PdH pair |
| `exp6.py`, `polar.py` | dose matching, the polar network |
| `exp8.py` | silicon at two exposure times |
| `exp9.py`, `exp9c.py` | added frames |
| `exp10.py`, `exp10b.py` | pretrained networks |
| `exp12.py`, `convert_erlangen.py` | Gd2O3 and gold (`ON=1` gives the reported version) |
| `exp13.py`, `images.py`, `figures_paper.py` | training curves, network features, images, figures |

## Use of AI
The code was written and run with the help of Claude (Anthropic), which also assisted with the literature search and the text. The author is responsible for the content.

## How to cite
Use the "Cite this repository" button on GitHub, or see [CITATION.cff](CITATION.cff).

## Licence
Code: MIT. The scans, and the pictures made from them, stay under the licences of their sources (see [DATA.md](DATA.md)).
