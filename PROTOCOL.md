# Protocol (fixed 25 Dec 2026, before any model was trained on this enlarged set)
Question: can a 4D-STEM classifier use electron dose instead of the material, and does testing on an unseen lab reveal it?

Already seen before this was written: the pilot (SrTiO3 vs frameworks, 5,000 electrons) and fake data with nothing planted, where dose alone gave 0.97-1.00.

Inclusion: published scan on the hub, plain round bright-field disk, radius >= 11 px, stable beam, known electron scale.
Excluded after looking at images only: Au (patterned aperture), PBTTT (moving beam, unknown gain), PdCuSi (oval disk, radius 9.7 px).
Not used: files with a beam radius below 11 px on their card, files with no specimen, normalised files.
La3Ni2O7, Si and diamond share detector, beam angle and scan step, so they are treated as ONE instrument group: never train on one and test on another.

| Exp | What | Prediction | Would count against the idea |
|---|---|---|---|
| 1 | Meaningless labels: 8 robust datasets, all 35 ways to split 4 vs 4. Train on other labs, test on an unseen lab. Equal dose vs dose tied to label. | equal dose: about 0.5 or lower; tied: near 1 | tied dose stays near 0.5 |
| 2 | Same as 1 for dose ratios 1.05 to 5 | rises with ratio, above 0.9 by ratio 2 | needs very large ratios |
| 3 | Same test samples with the dose swapped | accuracy falls far below 0.5 | stays above 0.5 |
| 4 | Common normalisations and three model types | most do not remove the effect | simple scaling removes it |
| 5 | Robust vs fragile, doses as recorded; then remove electrons from held-out robust scans | predictions flip to "fragile" | predictions stay |
| 6 | SrTiO3 vs frameworks across labs: train at tied dose, matched dose or random dose; test at usual, equal and swapped dose | matching or random dose fixes the swap failure | fixes do not help |
| 7 | Two real recordings at different dose (PdH) | behave like computer-thinned data | they do not |
Uncertainty: the unit is the dataset or label split, never the single pattern.

Amendment, 25 Dec 2026, after results: NdNiO3 corrected to NaNbO3; NaNbO3 and PdH merged into one source group; experiment 7 now trains on La3Ni2O7, Si and SrTiO3 (Merlin) only, because NaNbO3 shares a group with PdH.

# Added plan, 25 Dec 2026 (written before training on any of these data)
Only averages and single example frames of the silicon scans had been looked at when this was written.

**Exp 8. Real exposure pair (Harikrishnan KP et al., arXiv 2509.08321; Si wedge, EMPAD, Cornell).** Same sample type and beam current, 1 ms and 10 ms per pattern,
at two beam angles (1.6 and 3 mrad). The last two detector rows in the hub files hold metadata, not electrons, and are removed.
- 8a. Label = half of the scan (top/bottom, or left/right): it should carry little. Tie it to exposure, train at one beam angle, test at the other. Report usual, swapped and equal exposure. No electrons removed by computer.
  Prediction: usual > 0.9, swapped < 0.1. If swapped > 0.4 the claim fails on real exposures.
- 8b. Train 1 ms vs 10 ms at one beam angle. Then test at the other angle: (i) real 1 ms, (ii) real 10 ms, (iii) 10 ms scan with 90 % of electrons removed by computer, (iv) ten neighbouring 1 ms frames added.
  Prediction: (iii) is called 1 ms and (iv) is called 10 ms. If not, computer removal is not a good stand-in for real exposure, or the cue is something other than dose.
**Exp 9. Real counts by adding recorded frames.** Train on the 8 crystal scans with meaningless labels tied to dose (1,000 vs 2,000). Test on MIL-101 and UiO-66 (unseen lab) made by adding few or many recorded frames, keeping every electron.
  Prediction: more frames -> called the high-dose class in > 0.8 of patterns, fewer -> < 0.2.
**Exp 10. Pretrained networks.** Meaningless labels, unseen lab, dose ratios 1 and 2 (1,000 electrons): frozen ResNet-18, ConvNeXt-Tiny and DINOv2-S features with a linear classifier (all splits), and ResNet-18 trained end to end (subset of splits).
  Prediction: tied > 0.9, swapped < 0.1.
**Exp 11. Lab independence.** Küçükoğlu et al. shares authors with Ribet et al. and possibly Strauch et al.; repeat Exp 5 with these three as one group.
All results are reported whatever the outcome.

# Added plan, 25 Dec 2026, evening (written before any model saw these data)
**Exp 12. Two real low-dose scans from a new lab (Erlangen; You et al. 2026, Zenodo 18008901, CC BY 4.0; mirror on the hub).** Replaces the SrTiO3 pair, whose storage server could not be reached.
Au: gold file "Au30mrad-lowdose", Dectris ARINA, 200 kV. Gd2O3 nanohelices: Timepix4, 60 kV. Both hold recorded counts. Checked and rejected: Co3O4 and carbon files of the same record, which the paper describes as simulated.
Looked at before writing: average patterns, single frames, total counts, noise statistics. One electron often gives more than one count (variance/mean 1.4 and 1.6). Blank frames (below half the median) are dropped.
- 12a. As exp 9: meaningless labels tied to dose on the 8 crystal scans, test on patterns made by adding k recorded frames. Doses 1,000/2,000 for Gd2O3 and 4,000/8,000 for Au. Prediction: < 0.2 called high-dose class well below the lower dose, > 0.8 well above the higher dose.
- 12b. Robust versus beam-sensitive models of exp 5, trained on all 14 scans at recorded doses. Test on Au and Gd2O3 as recorded and with frames added. Neither is a framework or protein. Prediction: as recorded > 0.8 called beam-sensitive; with about 30,000 counts < 0.5.
- 12c. Control: many frames added, then cut back to the single-frame count. Prediction: same answer as the single frame.

# Added 26 Dec 2026: runs for illustration (after all results were known)
**Exp 13.** Same models, data and settings as before, with logging added: (a) loss and accuracy during training for the CNN with meaningless labels (dose tied or equal), (b) the same for the polar network in the dose-matching task, (c) principal components of frozen ResNet-18 features, (d) logistic weights, (e) noise statistics of single patterns. No new claims are tested.
**Exp 12d (correction, 26 Dec 2026).** Virtual images made for the figures show that the Gd2O3 scan is mostly support film beside the nanohelix, and that the gold scan has gaps. Exp 12 drew positions from the whole scan. It is repeated with positions on the specimen only (outer signal above an Otsu threshold, smoothed; added frames must lie on the specimen). Written before running. If the on-specimen result differs, it replaces the old one. Also: register the 1 ms and 10 ms silicon scans to see whether they show the same area.
**Outcome of 12d.** Same conclusions. Called beam-sensitive as recorded: Gd2O3 100 %, gold 99-100 % (network), 97 % and 47 % (logistic). Gold with 3 and 4 frames: 3 % and 1 %. Gd2O3 with 36 frames 24 %, with 169 frames 24-80 %. Gold cut from 16 frames to the count of one: 99 % (network), 97 % (logistic).
