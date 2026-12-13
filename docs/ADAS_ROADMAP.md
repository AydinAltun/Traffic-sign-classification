# From benchmark classifier to an ADAS TSR function

This repository is a learning-scale classifier trained on GTSRB. A production
Traffic Sign Recognition (TSR) function, for example one feeding Intelligent
Speed Assistance (ISA) under EU Regulation 2019/2144 and its delegated
Regulation (EU) 2021/1958, has a much larger scope. This note lists the gaps
and the order in which it would make sense to close them here.

## What the repo now covers

| Concern | Where |
| --- | --- |
| Reproducible training (pinned deps, seeds, CI) | `requirements.txt`, `tsr/train.py`, `.github/workflows/ci.yml` |
| Per-class metrics and most frequent confusions | `tsr/evaluate.py` |
| Confidence calibration (ECE) and reject option: coverage vs. false-accept rate per threshold | `tsr/evaluate.py` |
| Robustness screening under synthetic darkness, glare, fog, noise, blur, occlusion, compression | `tsr/robustness.py` |
| Regional edge cases and region-aware speed-limit rules | `tsr/scenarios.py`, `tsr/isa.py`, [REGIONAL_EDGE_CASES.md](REGIONAL_EDGE_CASES.md) |
| Colour 48-class regional model trained with synthetic UK/IE/IoM signs | `tsr/synth.py`, `tsr/regional.py`, [REGIONAL_MODEL.md](REGIONAL_MODEL.md) |
| Embedded export (TFLite fp32 / fp16 / full-int8) with accuracy and latency per variant | `tsr/export.py` |

## Gaps, roughly in priority order

1. **Detection before classification.** The model needs a cropped sign. A real
   pipeline is camera frame -> detector (e.g. a small YOLO-style network trained
   on GTSDB or the Mapillary Traffic Sign Dataset) -> classifier -> tracker.
2. **Temporal fusion and tracking.** Decisions should be made per tracked sign
   over several frames (vote or filter the class probabilities), not per frame.
   This is the main lever for false-positive suppression.
3. **Supplementary plates and context.** Speed limits are often qualified by
   plates (time windows, vehicle classes, wet road, "end" signs, distance).
   GTSRB has none of these. Implicit limits (town entry, motorway) also matter
   for ISA, and are usually fused with map data.
4. **Regional sign sets.** GTSRB is German only. Other markets differ in shape,
   colour, typeface and units (for example UK limits are in mph, and the
   national speed limit sign has no number). Class definitions should come from
   a per-market catalogue, not a fixed 43-class list.
5. **Real adverse-condition data.** Synthetic corruptions in `tsr/robustness.py`
   are a screening tool. Coverage of the operational design domain (night,
   rain, snow, low sun, dirty or damaged signs, LED variable message signs and
   their flicker) needs recorded and labelled data.
6. **Safety argumentation.** Misreading a limit is a performance limitation
   rather than a hardware fault, so ISO 21448 (SOTIF) is the relevant frame:
   define triggering conditions, measure false-accept rates on scenario-based
   test sets, and keep a known-unknowns list. The risk-coverage table from
   `tsr.evaluate` is a starting point for setting the display threshold.
7. **Target-hardware validation.** Latency from `tsr.export` is measured on the
   development host. Real budgets must be measured on the target SoC with its
   own delegate/accelerator and full camera pipeline.

## Suggested next steps for this repo

* Add a detector stage and an end-to-end demo on dashcam video.
* Add a temporal voting tracker and report per-track rather than per-frame metrics.
* Add a second sign set (UK/IE/IoM, from real labelled crops) with advisory and
  "other sign" classes, trained on colour input.
* Add a supplementary-plate reader so `tsr.isa` receives plates from perception.
