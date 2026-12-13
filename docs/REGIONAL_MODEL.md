# Regional colour model (UK, Ireland, Isle of Man)

A second model, trained with `python -m tsr.train --regional`, that addresses
the gaps found by the edge-case suite in
[REGIONAL_EDGE_CASES.md](REGIONAL_EDGE_CASES.md).

## What changed compared with the GTSRB model

| | GTSRB model | Regional model |
| --- | --- | --- |
| Input | Grayscale, histogram-equalised | **Colour**, contrast equalised on lightness only, so hue survives |
| Classes | 43 (GTSRB) | 48: GTSRB + *Speed limit 40*, *Advisory speed (green ring)*, *LED speed sign, not lit*, *Roadworks (orange diamond)*, *Other / unknown sign* |
| Speed-limit classes | Named in km/h | Named by the number on the sign; the unit comes from the region (`tsr.isa`) |
| Training data | GTSRB (34,799 real photos) | GTSRB + 19,050 synthetic images (`tsr.synth`) |

Class definitions and the mapping to the decision layer are in
[`tsr/regional.py`](../tsr/regional.py).

## Data and licences

* **Real photos:** GTSRB only. Check the GTSRB terms on the
  [official site](https://benchmark.ini.rub.de/gtsrb_dataset.html) before any
  commercial use.
* **Synthetic images:** drawn locally by `tsr/synth.py` with Pillow, using
  whatever bold TrueType fonts are installed (here DejaVu, Liberation, Inter,
  FreeSans, Carlito and others), random perspective, lighting, glare, blur,
  noise, JPEG artefacts and backgrounds. No third-party images are used, so the
  generated data carries no dataset licence.
* **Why no real UK / IE / IoM photos:** none could be fetched from the build
  environment. The largest public set with these signs, the Mapillary Traffic
  Sign Dataset, is licensed CC BY-NC-SA (non-commercial). Real labelled crops
  are the most important next step (see below).

## Results

GTSRB test set (12,630 real photos):

| Metric | GTSRB model | Regional model |
| --- | --- | --- |
| Accuracy | 97.70% | **98.17%** |
| Macro F1 | 96.0% | **97.6%** |
| Expected calibration error | 1.5% | 1.1% |
| Wrong sign shown at 0.75 threshold | 1.50% | **1.13%** |
| Wrong sign shown at 0.99 threshold | 0.44% | **0.23%** |
| Real German signs sent to a new class | n/a | 25 (0.2%), mostly *Double curve* read as *Roadworks diamond* |

So adding colour and the new classes did not cost GTSRB accuracy; it improved it.

Edge-case suite (`python -m tsr.scenarios`), drawn with a **different
renderer** (OpenCV vector fonts, different geometry) from the training data,
50 perturbed crops each. *End to end* means classifier, then the region-aware
decision layer, with plate and countdown-marker context supplied:

| Scenario | GTSRB model: correct / wrong limit adopted | Regional model: correct / wrong limit adopted |
| --- | --- | --- |
| UK 30 (control) | 8% / 40% | **100% / 0%** |
| UK 40 | 0% / 0% | **100% / 0%** |
| Twenty's Plenty (advisory) | 98% / 2% | **100% / 0%** |
| LED school 20, lit | 24% / 18% | **100% / 0%** |
| LED school 20, not lit | 0% / 30% | **100% / 0%** |
| 40 with 7.5 t plate, from a car | 4% / 0% | **100% / 0%** |
| Countdown marker 30 | 6% / 0% | **100% / 0%** |
| National limit, GB single carriageway | 0% / 0% | **88% / 0%** |
| End of restriction, Isle of Man | 0% / 0% | **94% / 0%** |
| Irish roadworks with END plate | 0% / 0% | **100% / 0%** |

Robustness on GTSRB test (`python -m tsr.robustness`), accuracy at severity
1 / 3 / 5 and the share of images where a wrong sign is shown at severity 5:

| Corruption | GTSRB model accuracy | Regional model accuracy | GTSRB model wrong sign @5 | Regional model wrong sign @5 |
| --- | --- | --- | --- | --- |
| darken | 98 / 98 / 97 | 98 / 98 / 87 | 2% | 6% |
| overexpose | 96 / 88 / 71 | 96 / 86 / 65 | 19% | 26% |
| fog | 98 / 98 / 98 | 98 / 96 / 84 | 1% | 11% |
| gaussian_noise | 93 / 71 / 54 | 93 / 70 / 54 | 11% | 14% |
| motion_blur | 97 / 69 / 44 | 97 / 75 / 40 | 26% | 43% |
| defocus_blur | 98 / 96 / 71 | 98 / 97 / 77 | 15% | 11% |
| occlusion | 95 / 78 / 25 | 95 / 80 / 31 | 48% | 46% |
| jpeg | 92 / 86 / 41 | 92 / 84 / 33 | 21% | 25% |

**Trade-off:** keeping colour costs robustness at the most severe darkness,
fog and glare, where full histogram equalisation of a grayscale image used to
compensate. Mild and moderate conditions are unchanged. Wrong signs under
severe motion blur rise from 26% to 43%. Both are worth targeting next with
photometric augmentation (brightness, contrast, haze) during training and with
real night and bad-weather crops.

Embedded export (`python -m tsr.export`): int8 TFLite is 0.35 MB, 0.14 ms per
image on one CPU thread of the development machine, and 98.23% on GTSRB test
(no loss from quantisation).

## How far to trust this

* **These edge-case numbers are synthetic to synthetic.** The held-out renderer
  is different from the training renderer, but both are clean drawings. Real
  signs have dirt, fading, retro-reflection, stickers, partial occlusion, LED
  flicker and camera-specific colour. The edge-case results show that the
  pipeline and classes work; they do not show field performance.
* **The GTSRB numbers are real** and are the main evidence that nothing
  regressed.
* Context the classifier does not see is still assumed: plates (vehicle class,
  time window, END) and countdown bars are supplied from ground truth in the
  end-to-end score. A plate detector/reader is still needed.

## Next steps

1. Collect real crops for each new class and each scenario: day, night, lit and
   unlit LED, worn and dirty signs. Even 100 to 200 per class would let the
   real-world numbers replace the synthetic ones here. Keep them as a fixed
   regression set.
2. Fine-tune on real crops with synthetic data as a supplement, and track the
   real-crop numbers per class.
3. Add the plate reader and countdown-bar detection, so the end-to-end score
   no longer needs ground-truth context.
