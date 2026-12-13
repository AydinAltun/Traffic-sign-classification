# Traffic sign recognition (GTSRB)

A convolutional neural network that classifies the 43 classes of the
[German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html),
plus a small webcam demo.

The project started in 2021 as a single notebook (kept for reference in
[`notebooks/original_2021_exploration.ipynb`](notebooks/original_2021_exploration.ipynb)).
It is now a small, tested Python package that runs on current TensorFlow / Keras 3.

## Results

Trained on CPU with the defaults (`python -m tsr.train`, seed 42, 30 epochs):

| Metric (GTSRB test set, 12,630 images) | 2021 notebook | Now |
| --- | --- | --- |
| Accuracy | 95.3% | **97.7%** |
| Macro F1 | not measured | 96.0% |
| Expected calibration error | not measured | 1.5% |
| Wrong sign shown at 0.75 threshold | not measured | 1.5% of images (98.7% coverage) |
| Wrong sign shown at 0.99 threshold | not measured | 0.4% of images (95.2% coverage) |

Weakest classes: *Pedestrians* (F1 0.54, often read as *Road narrows on the
right*) and *Road narrows on the right* (0.76).

**Robustness** (`python -m tsr.robustness`, accuracy at severity 1 / 3 / 5):
darkness and fog have little effect (histogram equalisation compensates).
Glare (96 / 88 / 71%), sensor noise (93 / 71 / 54%), motion blur (97 / 69 / 44%)
and occlusion (95 / 78 / 25%) are the weak spots. Under heavy occlusion a wrong
sign is shown above the threshold for 48% of images.

**Embedded export** (`python -m tsr.export`, 1 CPU thread on the dev machine):

| Variant | Size | Latency | Accuracy |
| --- | --- | --- | --- |
| fp32 | 1.3 MB | 0.62 ms | 97.70% |
| fp16 | 0.66 MB | 0.65 ms | 97.70% |
| int8 | 0.35 MB | 0.13 ms | 97.68% |

**Regional colour model** (`python -m tsr.train --regional`): colour input,
48 classes (adds 40, advisory green ring, unlit LED sign, Irish roadworks
diamond, other/unknown), trained on GTSRB plus synthetic UK/IE/IoM signs.
98.17% on GTSRB test, and every edge case from the suite below handled
end to end on held-out drawn signs. Real-photo validation is still missing. See
[docs/REGIONAL_MODEL.md](docs/REGIONAL_MODEL.md).

**Regional edge cases** (UK, Isle of Man, Ireland): see
[docs/REGIONAL_EDGE_CASES.md](docs/REGIONAL_EDGE_CASES.md). In short, the
GTSRB model does not transfer to UK-style signs, has no "unknown" output, and
loses the ring colour that separates advisory from regulatory signs.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m tsr.data                     # downloads train.p / valid.p / test.p into ./data
python -m tsr.train --epochs 30        # writes models/tsr.keras + history.csv
python -m tsr.train --regional --out-dir models/regional   # colour, 48 classes, + synthetic UK/IE/IoM
python -m tsr.evaluate                 # writes reports/metrics.json + confusion_matrix.csv
python -m tsr.robustness               # accuracy under darkness, glare, fog, blur, occlusion...
python -m tsr.export                   # TFLite fp32/fp16/int8 + size, latency, accuracy
python -m tsr.scenarios                # UK / Isle of Man / Ireland edge-case suite
python -m tsr.synth --out data/synth_test.npz --seed 1000   # extra synthetic test set
python -m tsr.webcam                   # live demo, press q to quit
```

`python -m tsr.train --help` lists all options (`--seed`, `--lr`, `--batch-size`,
`--balance-classes` for inverse-frequency class weights).

## Data

The pickled 32x32 RGB version of GTSRB (34,799 train / 4,410 validation /
12,630 test images) that the original notebook used. `python -m tsr.data`
fetches it automatically. Class names are in [`signnames.csv`](signnames.csv).
The dataset is imbalanced (180 to 2,010 training images per class), so look at
per-class F1 in `reports/metrics.json`, not only overall accuracy.

## Pipeline

| Step | What it does |
| --- | --- |
| Preprocessing (`tsr/data.py`) | RGB to grayscale, histogram equalisation, scale to [0, 1]. One function shared by training, evaluation and the webcam so inputs always match. |
| Augmentation (`tsr/model.py`) | Random shift, zoom and small rotation as Keras layers, active only during training. No flips, since flipping changes the meaning of signs such as *keep left* / *keep right*. |
| Model | Three conv stages (32/64/128 filters, batch norm, dropout), global average pooling, dense head. About 0.3M parameters. |
| Training (`tsr/train.py`) | Adam, early stopping, LR reduction on plateau, best checkpoint saved in the native `.keras` format, fixed seed. |
| Evaluation (`tsr/evaluate.py`) | Test accuracy, per-class precision/recall/F1, confusion matrix, most frequent confusions, calibration error and a risk-coverage table (how many signs are shown vs. how many wrong signs are shown, per confidence threshold). |
| Robustness (`tsr/robustness.py`) | Synthetic corruptions at three severities, applied before preprocessing. |
| Regional edge cases (`tsr/scenarios.py`, `tsr/isa.py`) | Drawn UK/IoM/IE sign types (advisory 20, LED school sign, lorry plate, countdown marker, national limit, roadworks END) checked against the classifier and a region-aware speed-limit decision layer. |
| Export (`tsr/export.py`) | TFLite fp32, fp16 and full-integer int8 (calibrated), each with size, 1-thread CPU latency and test accuracy. |

## Limitations

See [docs/ADAS_ROADMAP.md](docs/ADAS_ROADMAP.md) for what separates this from a
production TSR function (detection, tracking, supplementary plates, regional
sign sets, SOTIF) and the planned next steps.

* This is a **classifier**, not a detector: it expects a cropped sign. The
  webcam demo classifies the box in the centre of the frame. Finding signs in a
  full road scene needs a detection model (for example YOLO trained on GTSDB or
  Mapillary Traffic Sign Dataset) in front of this classifier.
* GTSRB contains only German signs under fairly good conditions; expect lower
  accuracy on other countries' signs, at night, in rain, or with occlusion.

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q          # fast smoke tests, no dataset needed
```

CI runs the same checks on every push and pull request.

## License

MIT, see [LICENSE](LICENSE).
