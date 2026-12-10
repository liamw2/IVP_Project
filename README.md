# Video Frame Interpolation — IVP Final Project

Given two frames `I0` and `I1`, predict the frame halfway between them.
Our baseline, **MiniVFI v0**, is a small U-Net-style network written from scratch.
Its design is *inspired by* FeatureFlow (Gui et al., CVPR 2020): it feeds a structure
prior (Sobel edges) to the network and fuses the two frames in feature space. It is
**not** a reproduction of FeatureFlow: it reuses none of its code and has no deformable
alignment, no BDCN edge network and no second refinement stage.

## Current status (Dec 10)

- v0 retrained on the full training set (80 epochs, cosine LR): **best val PSNR 33.69 dB** (epoch 78).
- Training has converged: the last 20 epochs added only ~0.1 dB. Further gains need
  architectural changes, not more training.
- Next: full test-set evaluation, then the ablation and alignment experiments below.

## Plan

| Step | Notebook | What it answers | Status |
|---|---|---|---|
| 1 | `v0_full_train.ipynb` | How far does v0 get with all data and longer training? | Done |
| 2 | `02_test_eval.ipynb` | PSNR/SSIM on the full 3,782-triplet test set (linear blend, midterm v0, v0_full); saves per-image scores to `results/` | In progress |
| 3 | `03_ablation_rgb_only.ipynb` | Does the Sobel edge prior help? (v0 vs. v0 without Sobel, both on the 5k subset) | Dec 10 |
| 4 | `04_alignment.ipynb` | Does explicit alignment (deformable convolution before fusion) reduce blur? Trained on the 5k subset, then on the full set if it helps | Dec 10–11 |
| 5 | `05_failure_analysis.ipynb` | Where do the gains come from? Test set split into small/medium/large motion (using linear-blend PSNR as a proxy); visual comparisons | Dec 11 |
| opt. | — | Occlusion-aware blending, only if time allows | — |
| — | — | Presentation (Dec 15) and final report (Dec 18) | Dec 12–18 |

Arbitrary time-step interpolation is dropped: Vimeo-90K triplets only have ground
truth for the middle frame, so it cannot be evaluated. It goes under future work.

### Open tasks that need no coding

- Look up FeatureFlow's reported Vimeo-90K PSNR/SSIM for the reference row of the main table.
- Turn the midterm Introduction and Related Work into the final version. Fix two things
  from the midterm: v0 was trained on a 5,000-triplet subset (not ~51,000), and
  upsampling is *bilinear*.
- Set up the presentation outline; numbers and figures will be filled in as they come.

## Experiment rules

To keep results comparable:

- **Change one thing at a time.** Every new model is v0 plus exactly one change
  (no Sobel, + alignment, + occlusion blending). Encoder, decoder, channels, loss and
  optimizer stay the same.
- **Two training settings only.**
  - *Comparison runs:* the same 5,000-triplet subset of `splits/train.txt`, same epochs,
    LR schedule and seed. A 5k v0 is retrained under this setting as the control.
  - *Final run:* the full training split, same settings as `v0_full` (80 epochs, cosine).
- **Use `splits/`.** Validation is `splits/val.txt` (500 triplets held out from the
  official train list). The official test list is used only for final evaluation.
- **Naming:** `name="..."` in `train_model` sets `checkpoints/<name>.pt` (best),
  `checkpoints/<name>_last.pt`, `logs/<name>.txt` and `logs/<name>.json`.

## Repository layout

| Path | Purpose |
|---|---|
| `data.py` | `VimeoTriplet` dataset (`train` / `val` / `test`) and `make_splits` |
| `model.py` | `MiniVFI` (use `use_edge=False` for the RGB-only ablation) |
| `engine.py` | Charbonnier loss, `evaluate`, `train_model` (Adam + cosine LR, logging, checkpoints) |
| `metrics.py` | `psnr`, `ssim` for one predicted frame |
| `splits/` | `train.txt` (50,813) and `val.txt` (500). Committed so everyone uses the same split |
| `logs/` | Per-epoch training logs and loss/PSNR history |
| `checkpoints/` | Model weights. **Not in Git** (ask Haoyuan for the files) |
| `baseline.ipynb` | Midterm baseline. Kept as a record; **do not re-run** (the data split has changed since) |
| `dataset_check.ipynb` | Dataset integrity check |

## Dataset

- Vimeo-90K triplet: 51,313 training and 3,782 test triplets, 448×256.
- `im1.png` and `im3.png` are the inputs, `im2.png` is the target. Pixels scaled to [0, 1].
- Training augmentation: random 256×256 crop, horizontal flip (p = 0.5), temporal
  reversal that swaps `I0` and `I1` (p = 0.5). No augmentation for val/test.

## Model (v0)

Input per frame: RGB plus a Sobel edge map (gradient magnitude of the grayscale image,
fixed kernels, not trained), 4 channels in total.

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
- Encoder weights are shared between the two frames. Upsampling is bilinear (×2).
- The output is a residual added to the linear blend: `pred = (I0 + I1) / 2 + out`.
- Parameters: 1,052,963. Height and width must be divisible by 4.

## Training settings

| Setting | Midterm v0 | v0_full |
|---|---|---|
| Training data | 5,000 triplets (old split) | 50,813 triplets (`splits/train.txt`) |
| Validation | 500 triplets from the test list | 500 triplets, `splits/val.txt` |
| Epochs | 20 | 80 |
| Learning rate | Adam, 2e-4 constant | Adam, cosine 2e-4 → 1e-6 |
| Loss / batch size / seed | Charbonnier / 16 / 42 | same |
| Model selection | Best val PSNR | same |

Environment: PyTorch 2.7.1 + CUDA 12.8, NVIDIA RTX 5080. One epoch of full training
takes about 5 minutes; 80 epochs take about 7 hours.

## Results so far

| Method | Training | Evaluated on | PSNR (dB) | SSIM |
|---|---|---|---|---|
| Linear blend | — | old val (500 from test list) | 25.71 | 0.7626 |
| v0 (midterm) | 5k, 20 epochs | old val (500 from test list) | 30.70 | — |
| v0_full | 50,813, 80 epochs | new val (`splits/val.txt`) | 33.69 | — |

The old and new validation sets differ, so 30.70 and 33.69 are **not directly
comparable**. Comparable test-set numbers come from `02_test_eval.ipynb`.

## Evaluation

- PSNR per image on [0, 1] values, `10 * log10(1 / MSE)`, averaged over images.
- SSIM with `skimage.metrics.structural_similarity` on RGB, data range 1.0.

## How to run

```
conda activate featureflow
cd /d "<path to>\IVP_Project"
jupyter lab
```

1. Set `ROOT` in each notebook to your `vimeo_triplet` folder.
2. Dependencies: PyTorch, torchvision, `pip install scikit-image matplotlib`.
3. Long training runs can be executed headless, e.g.:

```
jupyter nbconvert --to notebook --execute v0_full_train.ipynb --output v0_full_train_run.ipynb --ExecutePreprocessor.timeout=-1
```

Progress is written to `logs/<name>.txt` after every epoch.
