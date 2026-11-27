# Brain MRI Tumor Segmentation with U-Net (PyTorch)

A U-Net trained from scratch in PyTorch to segment tumours in brain MRI slices, using the **LGG MRI Segmentation** dataset from Kaggle.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1GEcZs1vLR1hRg3TVUMRdt3u3oT-Euyyr)
![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-ee4c2c)

> **Disclaimer:** This is a research and educational project. It is **not** a medical device and must **not** be used for clinical decisions.

---

## Overview

The goal is to predict a binary tumour mask for each brain MRI slice. The project covers the full workflow: data download, patient-level splitting, augmentation, a custom U-Net, a combined BCE + Dice loss, training with mixed precision, evaluation on a held-out test set, and visualisation of predictions.

## Dataset

- **LGG MRI Segmentation**: [`mateuszbuda/lgg-mri-segmentation`](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
- Each sample is an MRI slice (`.tif`) with a matching binary mask (`*_mask.tif`), organised in one folder per patient.
- The data is downloaded automatically with [`kagglehub`](https://github.com/Kaggle/kagglehub). If Kaggle asks for credentials, the script calls `kagglehub.login()` and you paste your Kaggle username and API token.

## Method

| Stage | Details |
|---|---|
| Data split | **By patient** (80% train / 10% validation / 10% test, seed 42) |
| Preprocessing | RGB slices scaled to [0, 1], then per-image standardisation; masks binarised |
| Augmentation | Random horizontal flip, random rotation (±15°) and scaling (0.9 to 1.1), applied identically to image and mask |
| Model | U-Net with 4 down/up-sampling levels, base width 32 (32 → 512 channels), batch norm, transposed-conv upsampling |
| Loss | 0.5 × BCE-with-logits + 0.5 × Dice loss |
| Optimiser | AdamW (lr 1e-3, weight decay 1e-4) |
| Scheduler | `ReduceLROnPlateau` on validation Dice (factor 0.5, patience 3) |
| Training | 30 epochs, batch size 16, mixed precision (AMP) on GPU |
| Model selection | Checkpoint with the best validation Dice |
| Metrics | Dice coefficient and IoU (threshold 0.5) |

### Why split by patient?

Neighbouring slices from the same patient look very similar. A random slice-level split would put near-duplicates in both training and test sets and give an overly optimistic score. Splitting by patient ensures the test set only contains patients the model has never seen.

## Getting started

### Run on Google Colab or Kaggle (recommended)

1. Click the **Open In Colab** badge above (or upload the notebook to Kaggle).
2. Enable a GPU: `Runtime > Change runtime type > GPU` in Colab, or `Settings > Accelerator > GPU` in Kaggle.
3. Run all cells.

### Run locally

```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

pip install torch numpy matplotlib opencv-python kagglehub
python unet_brain_mri.py
```

A CUDA-capable GPU is strongly recommended. The script falls back to CPU, but training will be slow.

## Outputs

- `best_unet.pth`: weights of the best checkpoint (by validation Dice)
- Learning curves: training/validation loss, validation Dice and IoU
- Side-by-side figures (MRI, ground truth, prediction) for random test slices that contain a tumour

## Results

<!-- Fill in after running the notebook. -->

| Metric | Test value |
|---|---|
| Dice | _TBD_ |
| IoU | _TBD_ |
| Loss | _TBD_ |

You can add result figures here, for example:

```markdown
![Learning curves](images/learning_curves.png)
![Predictions](images/predictions.png)
```

## Limitations

- The model works on individual 2D slices and does not use 3D context between slices.
- Results come from a single patient-level split, so no confidence intervals are reported.
- Dice and IoU are computed over all pixels of the evaluation set, so slices with large tumours weigh more than slices with small ones.
- The dataset covers a single tumour type (lower-grade glioma), so performance on other tumours or scanners is unknown.

## Future work

- Pretrained encoders (e.g. ResNet or EfficientNet backbones) and architectures such as U-Net++ or Attention U-Net
- Cross-validation over patients and bootstrap confidence intervals
- Per-slice and per-patient metrics, including Hausdorff distance
- 2.5D or full 3D segmentation
- Threshold tuning and post-processing to remove small false-positive regions

## References

1. Ronneberger, O., Fischer, P., and Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. *MICCAI*.
2. Buda, M., Saha, A., and Mazurowski, M. A. (2019). Association of genomic subtypes of lower-grade gliomas with shape features automatically extracted by a deep learning algorithm. *Computers in Biology and Medicine*, 109.

## License

Released for research and educational purposes. Add a license file (e.g. MIT) before publishing, and check the dataset's own terms on Kaggle.
