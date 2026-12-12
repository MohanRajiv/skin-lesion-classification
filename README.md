# Skin Lesion Classification on HAM10000

Transfer learning for seven-class dermoscopic skin lesion classification, with a study of where the models overfit. Course project for CMPE 257 (San Jose State University) by Rajiv Mohan and Jin Ting Zhou.

We compare a small CNN trained from scratch against ImageNet-pretrained ResNet50, DenseNet-121 and EfficientNet-B0 on [HAM10000](https://doi.org/10.1038/sdata.2018.161), using lesion-level train/validation/test splits. Models are selected by validation macro-F1.

## Results

Best validation epoch, plus test results for the models evaluated on the test set (test was never used to choose models; `-` means not run).

| Model | Val acc | Val macro-F1 | Test acc | Test macro-F1 |
|---|---|---|---|---|
| Baseline CNN | 0.574 | 0.415 | 0.557 | 0.385 |
| ResNet50, 10 ep | 0.805 | 0.719 | 0.764 | 0.579 |
| DenseNet-121, 10 ep | 0.802 | 0.687 | - | - |
| EfficientNet-B0, 10 ep | 0.772 | 0.630 | - | - |
| EfficientNet-B0 all layers, 10 ep | 0.755 | 0.625 | - | - |
| ResNet50 layer4+fc, schedule | 0.823 | 0.713 | - | - |
| **ResNet50 all layers, schedule (final)** | 0.839 | 0.741 | 0.825 | 0.664 |

Melanoma recall of the final model is 0.52, so it is not suitable for clinical use. See the report for per-class results and the overfitting analysis.

## Repository layout

```
data/splits/        train.csv, val.csv, test.csv (lesion-level splits, committed)
src/
  make_splits.py            build the lesion-level splits
  eda.py                    dataset exploration
  train_ham10000.py         baseline CNN (also holds shared helpers: load_splits, CLASSES)
  resnet50_model.py         ResNet50 builder and transforms
  train_resnet50.py         ResNet50 training / evaluation
  densenet121_model.py      DenseNet-121 builder and transforms
  train_densenet121.py      DenseNet-121 training / evaluation
  efficientnet_model.py     EfficientNet-B0 builder and transforms
  train_efficientnet.py     EfficientNet-B0 training / evaluation
  evaluate_checkpoint.py    evaluate a saved checkpoint
reports/figures/    figures used in the report
pyproject.toml, uv.lock     pinned environment
outputs/            training outputs (gitignored)
```

## Setup

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/MohanRajiv/skin-lesion-classification.git
cd skin-lesion-classification
uv sync
```

### Data

Download HAM10000 (10,015 images) from
[Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) or the
[Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T) and extract it to any folder. That folder must contain
`HAM10000_metadata.csv` and the image folders (images are found by searching the folder recursively for `.jpg` files).
The dataset is not stored in this repository.

The split files in `data/splits/` are committed (7,152 train / 1,432 validation / 1,431 test images, stratified by class,
with every lesion kept in a single split), so you do not need to regenerate them. To rebuild them, see
`uv run python src/make_splits.py --help`.

## Running

Run all commands from the repository root. `DATA_DIR` is the folder from the Data step. Every training script takes it as
the first argument and writes to `outputs/<model>/` by default (override with `--output-dir`).

**Final model (ResNet50, all layers fine-tuned, warmup + cosine schedule):**

```bash
uv run python src/train_resnet50.py DATA_DIR --epochs 20 --batch-size 16 --fine-tune-all --evaluate-test
```

**ResNet50 with only layer4 and the head trained:** omit `--fine-tune-all`.

**Baseline CNN:**

```bash
uv run python src/train_ham10000.py DATA_DIR --epochs 20 --evaluate-test
```

**DenseNet-121 and EfficientNet-B0:**

```bash
uv run python src/train_densenet121.py --help
uv run python src/train_efficientnet.py --help
```

**Evaluate a saved checkpoint:** `uv run python src/evaluate_checkpoint.py --help`.

The test set is only evaluated when `--evaluate-test` is passed. Each run saves the checkpoint with the best validation
macro-F1, per-epoch validation metrics (`validation_metrics.csv`), and, with `--evaluate-test`, a per-class report and
confusion matrix.

## Training settings

| Setting | Value |
|---|---|
| Loss | Cross-entropy with class weights `N / (7 * n_k)` from training counts |
| Optimizer (pretrained) | AdamW, weight decay 1e-4 |
| Peak learning rates | 1e-5 earlier layers, 1e-4 layer4, 1e-3 new head |
| Schedule | 3 warmup epochs from 1% of peak, then cosine decay to 1e-6 |
| Baseline | Adam, lr 1e-3, batch size 32, 128x128 input |
| Pretrained input | torchvision default weights transforms (224x224 crop, ImageNet normalization) |
| Augmentation | Random horizontal and vertical flips (training only) |
| Seed | 42 |
| Model selection | Best validation macro-F1 |

## Reproducibility notes

- Runs used different hardware (Apple MPS or CPU) and batch sizes. Rerunning the same final configuration with seed 42
  gave a best validation macro-F1 of 0.732 once and 0.741 the second time, so expect about 0.01 run-to-run variation.
- Results are single-seed.
- Training loss and accuracy are not logged, only validation metrics.

## Limitations

HAM10000 is a single dataset with limited skin tones and imaging devices, there is no external validation, and the rare
classes (df: 17 test images, vasc: 20) make per-class test results noisy. This is a course project, not a clinical tool.

## Reference

P. Tschandl, C. Rosendahl, H. Kittler, "The HAM10000 dataset, a large collection of multi-source dermatoscopic images of
common pigmented skin lesions," *Scientific Data*, vol. 5, 180161, 2018.
