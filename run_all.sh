#!/usr/bin/env bash
# Repeats the whole study. Run from the top folder of the repository, after:
#   pip install -r requirements.txt
#   python3 code/download_data.py data        (about 19 GB)
#   and, for exp 12 and Fig. 14, the two You et al. scans (see DATA.md)
# On two CPU cores the whole study takes hours. No GPU is needed.
# It overwrites the files in results/ and figures/, so commit or copy them first if you want to compare.
set -euo pipefail
mkdir -p cache results figures
A="STO-Merlin STO-EMPAD NaNbO3 La3Ni2O7 Si Diamond PdH-500k PdH-200k SrYbF5 MOSS-6 Zr-BTB MIL-101 UiO-66 Zeolite-Beta Apoferritin"
P="STO-Merlin-p64 STO-EMPAD-p64 MOSS-6-p64 Zr-BTB-p64 MIL-101-p64 UiO-66-p64"

python3 code/cache.py data data cache $A $P                    # small integer-count patterns from the raw scans
python3 code/exp1_3.py                                         # meaningless labels, dose ratios, swap
python3 code/exp2b.py                                          # other electron counts, scans that break the dose pattern
for m in lr rf cnn; do python3 code/exp4.py $m; done           # preprocessing and model types
python3 code/exp5_7.py                                         # robust vs beam-sensitive, electron removal, PdH pair
SD=1 MODELS=CNN TAG=_s1 python3 code/exp5_7.py
SD=2 MODELS=CNN TAG=_s2 python3 code/exp5_7.py
LI_CORNELL=1 TAG=_licornell python3 code/exp5_7.py             # sensitivity: groups that share co-authors
for s in 0 1 2; do MERGE_EPFL=1 SD=$s TAG=_epfl_s$s python3 code/exp5_7.py; done
python3 code/exp6.py                                           # dose matching
python3 code/repeat.py                                         # new random draws, count-only rule
python3 code/recheck.py data | tee results/recheck.txt         # separate implementation
python3 code/exp8.py data logistic 0 logistic                  # silicon, 1 ms and 10 ms
for s in 0 1 2; do python3 code/exp8.py data network $s net$s; done
python3 code/exp9.py data data                                 # added frames
python3 code/exp9c.py data data
python3 code/exp10.py resnet18.a1_in1k resnet18                # pretrained networks (weights are downloaded)
python3 code/exp10.py convnext_tiny.fb_in1k convnext
python3 code/exp10.py vit_small_patch14_dinov2.lvd142m dinov2
python3 code/exp10b.py
for p in cnn polar inside; do python3 code/exp13.py $p; done   # training curves, network features, noise

if [ -f data/You2025_Gd2O3.h5 ] && [ -f data/You2025_Au_lowdose.h5 ]; then
  python3 code/images.py data data                             # average patterns and scan images
  python3 code/exp12.py data                                   # first version, positions from the whole scan
  ON=1 python3 code/exp12.py data                              # reported version, positions on the specimen
  python3 code/figures_paper.py figures
else
  echo "You et al. scans not found: skipping images.py, exp 12 and the figures (see DATA.md)"
fi
python3 code/summary.py
