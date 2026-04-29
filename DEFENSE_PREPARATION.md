**Project Overview**: Short: Image colorization using a U-Net that predicts a/b channels from L channel in LAB color space. Trained on images in `data/images` and evaluated with PSNR/SSIM/MSE.

**Files (quick map)**
- **train.py**: training loop, validation, visualization, metric computation. See [train.py](train.py)
- **dataset.py**: dataset class and dataloader creation (RGB→LAB, normalization). See [dataset.py](dataset.py)
- **model.py**: `ColorizationUNet` model architecture (encoder-decoder with skip connections). See [model.py](model.py)
- **evaluate.py**: scripts to evaluate saved models on test set. See [evaluate.py](evaluate.py)
- **api.py**: simple inference wrapper / web UI backend (if present). See [api.py](api.py)

**How to explain any single line of code (strategy)**
- **What it does**: name the operation (assignment, function call, import, loop, condition).
- **Why it's needed**: link to the algorithmic reason (data preprocessing, stability, performance, UX).
- **Types & ranges**: mention expected types and numeric ranges (e.g., L in [0,1], a/b normalized to [-1,1]).
- **Side-effects**: note device/GPU moves, in-place ops, state changes (optimizer.step, scheduler.step).
- **Possible issues**: numerical stability, dtype mismatches, shape mismatches, gamut clipping (lab2rgb warnings).

**Key functions — what to say for each (concise talking points)**
- **`lab_to_rgb_image(L_norm, ab_norm)` (train.py)**: converts normalized L and ab to RGB for visualization. Steps: denormalize (L*100, ab*127), clip to valid LAB ranges, concatenate channels, call `skimage.color.lab2rgb`, clip RGB to [0,1]. Mention: lab2rgb may clip out-of-gamut colors — this is normal; we clamp inputs to reduce warnings.
- **`compute_metrics(pred_ab, true_ab, L)` (train.py)**: builds RGB images from predicted/true ab, computes MSE/PSNR/SSIM per-sample and averages. Explain data_range=1.0 and channel_axis usage for SSIM.
- **`train_one_epoch(...)` (train.py)**: standard PyTorch training loop: model.train(), zero_grad, forward, loss, backward, gradient clipping, optimizer.step. Note: gradient clipping prevents exploding gradients.
- **`validate(...)` (train.py)**: model.eval() + @torch.no_grad(), computes loss and metrics without updating weights.
- **`save_sample_results(...)` (train.py)**: picks batch, builds comparison grid (grayscale / predicted / original), saves PNG.
- **`ColorizationDataset.__getitem__` (dataset.py)**: loads image, resizes, optional augmentation, converts to LAB, normalizes: L→[0,1], ab→[-1,1], returns tensors `L` shape [1,H,W], `ab` shape [2,H,W]. Mention: we use 127.0 divisor (and clip) — rationale: symmetric scaling for neural regression.
- **`create_dataloaders(...)` (dataset.py)**: splits dataset into train/val with fixed seed, enables augmentation for train subset, returns PyTorch DataLoader objects.
- **Model (`ColorizationUNet`) (model.py)**: explain encoder/decoder stages, skip connections, final conv producing 2 channels (ab). Mention activation on output (usually tanh/sigmoid if normalized) — check model code for exact final activation.

**Important lines to be ready to explain (examples)**
- `ab = np.clip(ab_norm * 127.0, -128.0, 127.0)` — denormalize a/b; clipping avoids invalid LAB values.
- `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` — stabilizes training.
- `scheduler.step(val_metrics['loss'])` — ReduceLROnPlateau uses validation loss to adjust LR.
- `@torch.no_grad()` and `model.eval()` in `validate` — disables grads and sets layers like BatchNorm/Dropout to eval mode.
- `lab2rgb(lab)` warning about negative Z values — means some LAB→XYZ→sRGB conversions are out-of-gamut; handled by clipping.

**Anticipated questions & suggested answers**
- Q: Why LAB instead of RGB? A: decouples luminance (L) from chrominance (a/b), reduces complexity — model predicts two channels instead of three and focuses on color.
- Q: Why L1 loss (nn.L1Loss) instead of L2? A: L1 is less sensitive to outliers and often yields sharper predictions for color regression; L2 could smooth results.
- Q: Why normalize a/b with 127 rather than 128? A: implementation choice; we clip to [-128,127] consistent with skimage ranges; using 127 maps [-1,1]→[-127,127], safe and consistent with previous code.
- Q: What causes lab2rgb warnings? A: model outputs predicted ab that, when combined with L, map to colors outside sRGB gamut causing negative intermediate XYZ values — skimage clips them; we reduce warnings by clamping and can suppress warnings if desired.
- Q: How do you evaluate colorization quality? A: PSNR/SSIM compare reconstructed RGB to ground truth; also visual inspection (save_sample_results). Note limitations: PSNR/SSIM may not fully capture perceptual color correctness.
- Q: How is overfitting controlled? A: data augmentation, validation split, early stopping logic (patience counter), weight decay, LR scheduler.

**Defense script / short pitch (1–2 minutes)**
- Explain goal: predict color (a,b) for grayscale input (L). Data pipeline: load RGB → convert to LAB → feed L to network → predict ab → denormalize → convert to RGB. Training: L1 loss on ab, metrics on RGB reconstructions. Key design choices: LAB space, U-Net architecture for local+global features, L1 loss for sharpness, scheduler+early stopping for stability.

**Commands (cheat-sheet)**
```
python train.py       # start training with CONFIG in train.py
python evaluate.py    # run evaluation script (if configured)
```

**Quick answers cheat-sheet (one-liners)**
- LAB conversions: `rgb2lab`/`lab2rgb` (skimage) — ranges: L[0,100], a/b[-128,127].
- Normalization: L→/100, a/b→/127 (to roughly [-1,1]).
- Model output: 2 channels (ab) matching dataset normalization.
- Metrics: PSNR/SSIM on RGB (data_range=1.0).

If you want, I can also:
- generate slide bullets per file for presentation
- create an annotated version of `train.py` with inline explanations
- produce a printable one-page cheat-sheet for rapid recalls

---
Prepared by your coding partner — tell me which extra format you prefer (slides / annotated file / cheat-sheet).
