# MiniVFI v0 — Baseline for Video Frame Interpolation

## Overview

Given two frames `I0` and `I1`, the model predicts the frame halfway between them.
MiniVFI v0 is a small U-Net-style network written from scratch. Its design is
inspired by FeatureFlow (Gui et al., CVPR 2020): it feeds a structure prior
(edges) to the network and fuses the two frames in feature space. It does not
reuse FeatureFlow code and does not include deformable alignment, the BDCN edge
network, or the second refinement stage.

## Files

| File | Purpose |
|---|---|
| `data.py` | `VimeoTriplet` dataset: loads frame triplets and applies augmentation |
| `metrics.py` | `psnr` and `ssim` for a single predicted frame |
| `baseline.ipynb` | Data check, linear-blend baseline, model, training, curves, visual results |
| `checkpoints/v0.pt` | Weights of the best epoch (by validation PSNR) |

## Pipeline

1. **Data check.** Count the entries in the train/test lists and confirm that every sequence exists on disk.
2. **Linear-blend baseline.** Predict the middle frame as `(I0 + I1) / 2` and report PSNR/SSIM. This is the floor any model must beat.
3. **Model.** Build MiniVFI and verify output shape and parameter count on random input.
4. **Training.** Minimize the Charbonnier loss between prediction and ground truth; evaluate after every epoch; keep the checkpoint with the highest validation PSNR.
5. **Curves.** Plot train/validation loss and validation PSNR against the linear-blend line.
6. **Visual comparison.** Show linear blend, model output and ground truth side by side.

## Dataset

- Vimeo-90K triplet: 51,313 training and 3,782 test triplets, 448×256.
- In each triplet, `im1.png` and `im3.png` are the inputs and `im2.png` is the target.
- Pixel values are scaled to [0, 1].
- Training subset for this run: 5,000 triplets sampled from the training list with a fixed seed.
- Validation: 500 triplets sampled from the test list with a fixed seed, at full resolution.
- Training augmentation: random 256×256 crop, horizontal flip (p = 0.5), temporal reversal that swaps `I0` and `I1` (p = 0.5). No augmentation at validation.

## Model

Input per frame: RGB plus a Sobel edge map (gradient magnitude of the grayscale
image, fixed kernels, not trained), 4 channels in total.

| Stage | Operation | Output channels | Resolution |
|---|---|---|---|
| enc1 | ConvBlock | 32 | 1 |
| enc2 | MaxPool + ConvBlock | 64 | 1/2 |
| enc3 | MaxPool + ConvBlock | 128 | 1/4 |
| fuse1–3 | Concatenate the two frames' features at each level, ConvBlock | 32 / 64 / 128 | 1, 1/2, 1/4 |
| dec2 | Upsample fuse3, concatenate fuse2, ConvBlock | 64 | 1/2 |
| dec1 | Upsample dec2, concatenate fuse1, ConvBlock | 32 | 1 |
| out | 1×1 convolution | 3 | 1 |

- `ConvBlock` = two 3×3 convolutions, each followed by ReLU. No normalization layers.
- The encoder weights are shared between the two frames.
- Upsampling is bilinear with scale factor 2.
- The output is a residual added to the linear blend: `pred = (I0 + I1) / 2 + out`.
- Parameters: 1,052,963.
- `use_edge=False` removes the Sobel channel (3-channel input) for ablation.

## Training settings

| Setting | Value |
|---|---|
| Loss | Charbonnier, `sqrt((pred - target)^2 + 1e-6)`, averaged over pixels |
| Optimizer | Adam, learning rate 2e-4, no scheduler |
| Batch size | 16 |
| Epochs | 20 |
| Random seed | 42 |
| Model selection | Highest validation PSNR |
| Environment | PyTorch 2.7.1 + CUDA 12.8, NVIDIA RTX 5080 |

## Evaluation

- PSNR is computed per image on [0, 1] values as `10 * log10(1 / MSE)` and averaged over images.
- SSIM uses `skimage.metrics.structural_similarity` on RGB with data range 1.0.

## Results (500 validation triplets)

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Linear blend | 25.71 | 0.7626 |
| MiniVFI v0 (5,000 training triplets, 20 epochs) | 30.70 | not computed yet |

Validation PSNR rose every epoch (26.48 → 30.70) and was still increasing at
epoch 20, with no sign of overfitting.

## Known limitations

- No explicit motion estimation or alignment. The model removes ghosting but leaves moving regions blurry.
- Trained on a 5,000-triplet subset; training on the full set is the next step.
- The 500 validation triplets come from the test list and are also used to pick the best epoch, so the reported number is slightly optimistic. Final numbers should be computed on the full test set.
- Height and width must be divisible by 4.

## How to run

1. Set `ROOT` in the notebook to the `vimeo_triplet` folder.
2. Install dependencies: `pip install scikit-image matplotlib` (PyTorch and torchvision are assumed).
3. Run `baseline.ipynb` from top to bottom.