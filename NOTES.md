# Notes: all results, corrections and limits

Working notes of the study. "Exp" numbers are those of [PROTOCOL.md](PROTOCOL.md). "Lab" means the source group of a scan, "network" the neural network, "logistic" the logistic regression.

## Results
| Test | Result |
|---|---|
| Meaningless labels, 8 scans from 5 groups, all 35 splits, 1,000 electrons | 0.39 equal dose; 0.91 ratio 1.2; 0.998 ratio 1.5; 1.00 ratio 2. Swapped: 0.07 / 0.001 / 0.00 |
| Fresh random draws (3 repeats) | same within 0.01 |
| Separate code, one noise number per pattern | 0.92 at ratio 2, 0.10 swapped |
| More electrons per pattern | effect fades: ratio 2 gives 0.97 at 3,000 and 0.69 at 10,000 electrons |
| Some scans break the dose pattern (of 8) | 1 scan: 0.83; 2 scans: 0.63; 3 scans: 0.48 |
| Clean-up steps, ratio 2 | total, maximum, log, square root, clipping, median filter: 0.97-1.00 for all three model types. z-score: 0.99 for the network, 0.72 / 0.57 for the simpler models. Blur or 4x4 binning: 0.43-0.62 |
| Robust vs beam-sensitive at recorded dose, unseen labs (balanced accuracy) | logistic 0.80; network 0.76 / 0.61 / 0.74 for three seeds. A rule using ONLY the electron count: 0.92 |
| Same task, all patterns cut to equal dose | 0.51-0.60 logistic; 0.39-0.51 network |
| Remove electrons from robust crystals, down to 1,000 | network calls 99.9 % "beam-sensitive" (3 seeds); logistic 90 % |
| Apoferritin (beam-sensitive but many electrons per pattern) | called "robust" 100 % of the time by both models |
| **Real counts, unseen lab** (exp 9): MIL-101 and UiO-66 patterns made by adding recorded frames, nothing removed | network calls them the high-dose class in 0 % of patterns at about 700 electrons and 89-99 % at about 2,200. Same for logistic. Cutting 16 added frames back to the low count returns them to 0 % |
| **Two real low-dose scans, new lab** (exp 12a): Gd2O3 and gold, frames added, nothing removed | network and logistic: 0 % called the high-dose class as recorded, 100 % at 1.1 times the higher training dose or more. Cut back to the single-frame count: 0 % again |
| **Robust materials recorded at low dose** (exp 12b), models trained to tell robust from beam-sensitive | as recorded, the network calls 100 % of Gd2O3 and 99-100 % of gold patterns beam-sensitive (positions on the specimen). With 3-4 gold frames added: 3 % and 1 %. Gd2O3 falls to 24 % at 36 frames, then varies (24-80 % at 169), so its prediction of < 50 % at high counts is only partly met. Logistic: Gd2O3 97 %, gold only 47 % as recorded |
| **Real exposures** (exp 8): silicon recorded at 1 ms and 10 ms, train at one beam angle, test at the other | network 0.99 usual, 0.07 swapped (24 runs, worst 0.32). Logistic is weaker: 0.83 and 0.39 |
| Is computer removal realistic? (exp 8) | yes here: called "10 ms" in 3 % (real 1 ms), 2 % (10 ms with 90 % removed), 97 % (real 10 ms), 97 % (ten 1 ms frames added) |
| Larger pretrained networks (exp 10), ratio 2 | ResNet-18 0.993, ConvNeXt-Tiny 0.996, DINOv2-S 0.999; ResNet-18 trained end to end 1.000. Swapped: 0.000-0.003 |
| Two real PdH recordings at different dose | **Not reliable.** Low-dose scan called high-dose in 26 / 88 / 26 % of patterns for three seeds, high-dose scan 100 %. An earlier, cleaner result used a training scan from the same group and is withdrawn |
| SrTiO3 vs frameworks, dose tied 5:1 | 1.00 on unseen labs, 0.00 swapped, 0.50 at equal dose |
| Fix: match dose in training AND testing | honest accuracy 0.59 at 1,000 electrons, 0.74 at 5,000. Matching only the training data is not enough (0.38 to 0.77 depending on test dose) |

## Corrections made on 25 Dec 2026 after the literature review
- The hub card names one material NdNiO3. The deposit supports a paper on NaNbO3, so all files and figures now say NaNbO3.
- NaNbO3 and PdH both come from the Muller group (Cornell). They are now never split between training and testing. Experiments 1-5 and 7 were re-run; 6 is not affected.
- Li et al. (MOSS-6, Zr-BTB) share a co-author with that group. Grouping them together changes little: logistic 0.80, network 0.75.

## Correction made on 26 Dec 2026
Exp 12 first drew positions from the whole scan, and about two thirds (Gd2O3) and one third (gold) of them missed the specimen. `ON=1 exp12.py` uses the specimen only and gives `exp12_on.json`, which the paper reports. The conclusions did not change.

## Limits
- 14 material sets from 8 source groups in one public hub. La3Ni2O7, Si and diamond share an instrument setup and were never split across train and test.
- "Lab" means source of the published scan. Source sites: Julich (Strauch), Monash (Sadri), Cornell, Tsinghua and linked (K3 scans), Berkeley (Ribet), EPFL (Kucukoglu). The EPFL paper shares authors with Berkeley. Treating EPFL, Berkeley and Julich as one group leaves the result unchanged (logistic 0.83; network 0.81 / 0.66 / 0.79).
- Real-recording evidence comes from one silicon sample (Cornell, 0.4-4 million electrons per pattern) and two frameworks (Zhang et al.). The silicon test crosses beam angle, not lab. The source paper does not say whether the 1 ms and 10 ms scans cover the same area; our image registration (26 Dec) shows that they do (no shift, correlation 0.992 and 0.996). The scans at the two beam angles also cover nearly the same area.
- In the silicon test the label (half of the scan) carries some real signal: equal-exposure accuracy averages 0.66 and reaches 0.99. Even so, the network follows exposure when the two conflict.
- The logistic model did not meet the predicted limits in the silicon test (0.83 / 0.39 against > 0.9 / < 0.1).
- The SrTiO3 pair of Sadri et al. (https://doi.org/10.26180/25815436) could not be downloaded: its storage server did not answer. Exp 12 takes its place.
- Exp 12 data: You et al. 2026, Zenodo 18008901, CC BY 4.0. "Gold" comes from the file name; the paper lists a diffraction grating replica at the same voltage and angle, and its page does not name gold. Confirm with the authors. The Co3O4 and carbon files in that record are simulated and were rejected.
- In these two scans one electron often gives several counts, so counts are not exactly electrons. Adding many frames also mixes neighbouring positions.
- The logistic model missed one prediction in exp 12b (gold as recorded 47 %, predicted above 80 %).
- The effect needs a dose pattern shared by nearly all labs, and patterns below roughly 3,000-10,000 electrons, for the models tested.
- The class "robust vs beam-sensitive" was built by us to test the idea. No published result is shown to be wrong.
- Network results at recorded dose vary a lot between seeds. MAPbI3 was prepared but not used (about 3 electrons per frame).
- When dose is cut, material information is also lost, so lower accuracy after matching alone does not prove a shortcut. The swap and removal tests do.
- The clean-up comparison used 6 splits for the network, 35 for logistic, 7 for random forest.
- Equal-dose scores below 0.5 are expected: removing one lab from balanced, meaningless labels leaves the other label in the majority.

## Against the protocol
Experiments 1-3, 5, 9 and 10 came out as predicted. 8 did for the network but not for the logistic model. 7 is inconclusive. 4: most steps fail, but blur and binning weaken the effect. 6: matching training data alone did NOT fix it.
Exp 8-12 were planned in writing before training on their data, but after seeing the results of 1-7. The first run of exp 8 stopped on a division by zero (thin-edge frames with no electrons in the outer ring); the feature formula was made safe and no data were removed. The exp 9 cut-back control was added after exp 9.
Added after seeing results: exp 2b, the repeats, the dose-only rule and the separate check.
