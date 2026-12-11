# Video Frame Interpolation — IVP Final Project

Given two frames `I0` and `I1`, predict the frame halfway between them.
Our baseline, **MiniVFI v0**, is a small U-Net-style network written from scratch.
Its design is *inspired by* FeatureFlow (Gui et al., CVPR 2020): it feeds a structure
prior (Sobel edges) to the network and fuses the two frames in feature space. It is
**not** a reproduction of FeatureFlow: it reuses none of its code and has no deformable
alignment, no BDCN edge network and no second refinement stage.

## Current status (Dec 10, evening)

- v0 retrained on the full training set (80 epochs, cosine LR): **test PSNR 33.21 dB,
  SSIM 0.9411** (linear blend: 25.61 dB, 0.7534). Training has converged.
- **Sobel ablation:** removing the Sobel edge input does not hurt; it is slightly better
  (+0.12 dB on the test set).
- **Method A (flow warping) works:** +1.19 dB over v0 under the same 5k training budget,
  and the gain grows with motion (+0.82 / +1.10 / +1.65 dB for small / medium / large motion).
- Tonight: Method A trained on the full training set (`04_flow_warp_full.ipynb`, 80 epochs).
- Next: Method B on the 5k subset.

## Plan

| Step | Notebook | What it answers | Status |
|---|---|---|---|
| 1 | `v0_full_train.ipynb` | How far does v0 get with all data and longer training? | Done |
| 2 | `02_test_eval.ipynb` | PSNR/SSIM on the full 3,782-triplet test set (linear blend, midterm v0, v0_full); saves per-image scores to `results/`. New models are added here as they are trained | Done |
| 3 | `03_ablation_rgb_only.ipynb` | Does the Sobel edge prior help? 5k v0 (the control for all comparison runs) vs. v0 without Sobel | Done |
| 4 | `04_flow_warp.ipynb` | **Method A.** Does explicit motion in pixel space reduce blur? | Done |
| 5 | `04_flow_warp_full.ipynb` | Method A on the full training set (80 epochs, same settings as v0_full), started early because A already clearly beats v0 | Running overnight |
| 6 | `05_deform_align.ipynb` | **Method B.** Does explicit alignment in feature space reduce blur? If B beats A on the 5k subset, B is also trained on the full set | Dec 11 |
| 7 | `06_failure_analysis.ipynb` | Where do the gains come from? Test set split into small/medium/large motion (using linear-blend PSNR as a proxy); visual comparisons | Dec 11 |
| opt. | — | Edge loss (Sobel loss on prediction vs. ground truth), occlusion-aware blending, or a second refinement stage, only if time allows | — |
| — | — | Presentation (Dec 15) and final report (Dec 18) | Dec 12–18 |

### The two motion methods

v0 has no motion estimation, which is why moving regions stay blurry. Both methods add
explicit motion handling to v0 and change nothing else, so each can be compared directly
with the 5k v0. Together they test FeatureFlow's central claim: is aligning in feature
space better than warping pixels? (Reference numbers follow the midterm report.)

**Method A — pixel-space flow warping** (from Deep Voxel Flow [7], AdaCoF [10], Super SloMo [9])

- The output head predicts 5 channels instead of a 3-channel residual: a flow field to
  each input frame (2 + 2) and one blending weight.
- Each input frame is sampled along its flow with bilinear sampling (`F.grid_sample`),
  and the two warped frames are mixed by the blending weight.
- No ground-truth flow is needed; the flow is learned end-to-end for the task (ToFlow [5]).
- Small change (about 20–30 lines), low risk.

**Method B — feature-space deformable alignment, "PDWN-lite"** (from PDWN [3], FeatureFlow [4])

- Before fusion, offsets are predicted from the two frames' features and a small local
  cost volume at 1/4 resolution, then upsampled and refined at 1/2 resolution
  (coarse-to-fine).
- Features are aligned with `torchvision.ops.deform_conv2d` and then fused as in v0.
- Simplified compared with PDWN: only two pyramid levels, and v0's encoder and decoder
  are kept instead of PDWN's own feature pyramid and synthesis network.
- More work and some risk: offsets can be unstable to train.

Not used, and why: SepConv [1] (kernel size limits the motion it can handle, memory-heavy),
Softmax Splatting [2] (needs a strong flow network, complex to implement), DAIN [8]
(needs a depth network), QVI [6] (needs four input frames; Vimeo-90K triplets have three).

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
  (no Sobel, + flow warping, + deformable alignment, + edge loss). Encoder, decoder, channels, loss and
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
| `model.py` | `MiniVFI` (v0; `use_edge=False` for the RGB-only ablation) and `MiniVFIFlow` (Method A) |
| `engine.py` | Charbonnier loss, `evaluate`, `train_model` (Adam + cosine LR, logging, checkpoints) |
| `metrics.py` | `psnr`, `ssim` for one predicted frame |
| `splits/` | `train.txt` (50,813) and `val.txt` (500). Committed so everyone uses the same split |
| `logs/` | Per-epoch training logs and loss/PSNR history |
| `results/` | Per-image test scores (`test_per_image.csv`) |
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

### Test set (all 3,782 triplets) — numbers for the report

| Method | Training | PSNR (dB) | SSIM |
|---|---|---|---|
| Linear blend | — | 25.61 | 0.7534 |
| v0 (midterm) | 5k (old split), 20 epochs, constant LR | 30.69 | 0.8956 |
| v0_5k (control) | 5k, 40 epochs, cosine LR | 30.86 | 0.8995 |
| v0_5k_rgb (no Sobel) | 5k, 40 epochs, cosine LR | 30.98 | 0.9021 |
| flow_warp_5k (Method A) | 5k, 40 epochs, cosine LR | **32.05** | **0.9243** |
| v0_full | 50,813, 80 epochs, cosine LR | **33.21** | **0.9411** |

Comparisons under the same 5k budget (paired over the 3,782 test triplets):

| Comparison | Mean ΔPSNR | Test images improved |
|---|---|---|
| No Sobel vs. v0_5k | +0.12 dB | 74% |
| Method A vs. v0_5k | +1.19 dB | 78% |

- **Sobel edges do not help.** A Sobel map is a fixed 3×3 linear filter, which the first
  convolution layer can learn by itself, so the extra input is redundant. This does not
  contradict FeatureFlow, whose BDCN edges come from a trained deep network. One training
  seed only, so we report it as "no improvement" rather than "harmful".
- **Explicit motion is the main lever.** Method A changes only the output head (66 extra
  parameters) and gains +1.19 dB.
- Full training adds +2.35 dB over v0_5k and +2.52 dB over the midterm v0, with the same architecture.
- v0_full is +7.60 dB over the linear blend.

Gain of Method A over v0_5k by motion size (test set split into thirds by linear-blend
PSNR, a proxy for how much the two frames differ):

| Motion | Triplets | Linear blend | v0_5k | Method A | Gain of A |
|---|---|---|---|---|---|
| Small | 1,261 | 30.68 | 35.43 | 36.25 | +0.82 |
| Medium | 1,260 | 25.33 | 30.61 | 31.71 | +1.10 |
| Large | 1,261 | 20.83 | 26.54 | 28.18 | +1.65 |

The gain grows with motion, as expected if it comes from handling motion. Caveat:
linear-blend PSNR also depends on texture (a flat region gives a high score even when it
moves), so it is only a rough proxy.
- The midterm v0 used 500 test triplets to pick its best epoch, so its test number is
  slightly optimistic. Its score on the full test set (30.69) is almost the same as on those
  500 triplets (30.70), so the effect is small.
- Per-image scores are in `results/test_per_image.csv` (used later for the failure analysis).

### Validation (training logs only, not for the report)

| Method | Validation set | Best val PSNR (dB) |
|---|---|---|
| v0 (midterm) | old: 500 from the test list | 30.70 |
| v0_full | new: `splits/val.txt` | 33.69 |

The old and new validation sets differ, so these two are not directly comparable.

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
