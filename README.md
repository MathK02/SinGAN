# SinGAN: reimplementation and study of padding, hyperparameters and discriminator losses

PyTorch reimplementation of **SinGAN: Learning a Generative Model from a Single Natural Image** (Shaham, Dekel, Michaeli, ICCV 2019), followed by three experiments: hyperparameter choices, boundary conditions (zero vs circular padding), and replacement of the adversarial discriminator by explicit patch-based losses.

Project for the *Deep Learning* course, MVA (ENS Paris-Saclay). Authors: Tristan Lecourtois and Mathéo Kina.

[Poster](poster.pdf) | [Original paper](paper.pdf) | [Notebook](SinGAN.ipynb)

## Contents

- [Summary](#summary)
- [Method](#method)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Experiments and results](#experiments-and-results)
- [Notes and limitations](#notes-and-limitations)
- [References](#references)

## Summary

SinGAN learns the internal patch statistics of one single image with a pyramid of fully convolutional GANs, and can then generate new images with the same global structure and textures but a different layout.

What this repository contains:

- A faithful reimplementation of the original multi-scale training (WGAN-GP, reconstruction loss, noise amplitude per scale) and of the SIFID metric used to monitor training.
- A study of hyperparameters and of zero vs circular padding, evaluated with SIFID.
- Three alternative generator losses replacing the discriminator: **Fréchet distance** on patch statistics, **Nearest Neighbour patch loss**, and an **Aligned NN patch loss**.

Main findings (see the [poster](poster.pdf) for details):

- Tuning hyperparameters improves image quality.
- Circular padding preserves local visual elements but breaks global spatial structure (misplaced objects, incoherent layouts), so zero padding is kept.
- Replacing the discriminator by an explicit loss reduces the training cost per scale while keeping the visual quality high.

## Method

An image `x` is downsampled into a pyramid `x_0, ..., x_N` (scale factor `r`, 0.75 by default). One generator `G_n` and one patch discriminator `D_n` are trained per scale, from coarse to fine, and frozen once trained. Generation starts from noise at the coarsest scale, and each generator refines the upsampled output of the previous one:

```
x~_N = G_N(z_N)
x~_n = G_n(z_n, upsample(x~_{n+1}))     for n < N
```

Each scale is trained with:

```
min_G max_D  L_adv(G, D) + alpha * L_rec(G)
```

- `L_adv`: WGAN-GP loss (gradient penalty weight `lambda_grad`).
- `L_rec = || G(z_rec, x~_rec_{n+1}) - x_n ||^2`: guarantees that a noise map reproducing the original image exists. The RMSE of this reconstruction also sets the noise amplitude of each scale.
- The discriminator is a Markovian patch discriminator with a receptive field of 11 x 11 (5 layers, 3 x 3 kernels), identical for the generator body (residual output: `G(z, y) = body(z) + y`).
- Quality is monitored per scale with **SIFID** (Single Image Fréchet Inception Distance), computed between the generated image and the real image at that scale.

### Alternative losses (notebook, section 2)

| Loss | Idea |
|---|---|
| **Fréchet distance** | Match the mean and covariance of real and generated patches, `||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^(1/2))`. No discriminator to train. |
| **Nearest Neighbour patch loss** | Each generated patch is pulled towards its closest real patch, `E_{p_g} min_{p_r} ||p_g - p_r||^2`. Also available in a batch-normalised variant (`NearestNeighborPatchLoss_5`). |
| **Aligned NN patch loss** | Patches are compared at identical spatial locations, which improves fine-scale consistency. |

## Repository structure

```
.
├── main.py             # entry point: configuration, pyramid, training on one image
├── training.py         # multi-scale training loop, D / G updates, SIFID tracking
├── models.py           # generator, WGAN discriminator, InceptionV3 feature extractor
├── functions.py        # helpers: pyramid, noise, draw_concat, gradient penalty, SIFID, config
├── imresize.py         # resizing utilities (Assaf Shocher's resizer)
├── visualization.py    # real vs fake figures across scales
├── SinGAN.ipynb        # full study: original SinGAN, sampling, alternative losses
├── requirements.txt
├── Input/              # source images (balloons, colusseum, etretat, tajmahal, zebra)
├── Output/             # generated samples (etretat, tajmahal, zebra)
├── plots/              # comparison figures (scales, padding, losses, learning rate)
├── paper.pdf           # original paper
└── poster.pdf          # project poster
```

The `.py` files implement the original SinGAN training. The alternative-loss experiments (Fréchet, NN, Aligned NN) and the sampling code are in `SinGAN.ipynb`.

## Quick start

### Installation

```bash
git clone https://github.com/MathK02/SinGAN.git
cd SinGAN
pip install -r requirements.txt
```

`requirements.txt` lists: matplotlib, scikit-image, scikit-learn, scipy, numpy, torch, torchvision. The pretrained InceptionV3 weights used for SIFID are downloaded by torchvision on first run, so an internet connection is needed once. A GPU is strongly recommended; the code falls back to CPU otherwise.

### Train on an image

1. Put your image in `Input/`.
2. In `main.py`, set the image name (default is `etretat.jpg`):

   ```python
   opt.input_name = 'your_image.jpg'
   ```

3. Run:

   ```bash
   python main.py
   ```

Models are saved in `TrainedModels/<image>/scale_factor=0.750000,alpha=10/`, with one sub-folder per scale (`real_scale.png`, `fake_sample.png`, `G(z_opt).png`, `netG.pth`, `netD.pth`, `z_opt.pth`) and the global `Gs.pth`, `Zs.pth`, `reals.pth`, `NoiseAmp.pth`.

### Generate new samples

Sampling is done in the notebook (`GenerateSamples`): load the four `.pth` files, then

```python
Gs       = torch.load(path + "Gs.pth",       map_location="cpu", weights_only=False)
Zs       = torch.load(path + "Zs.pth",       map_location="cpu", weights_only=False)
reals    = torch.load(path + "reals.pth",    map_location="cpu", weights_only=False)
NoiseAmp = torch.load(path + "NoiseAmp.pth", map_location="cpu", weights_only=False)

out = GenerateSamples(Gs, Zs, reals, NoiseAmp, n_samples=5)   # saves Sample_1.png ... Sample_5.png
```

The notebook was written for Google Colab (paths such as `/content/TrainedModels/...`); adapt them to your machine.

## Configuration

All hyperparameters are set in `get_arguments()` (`main.py`). Main values:

| Parameter | Default | Meaning |
|---|---|---|
| `scale_factor` | 0.75 | Ratio between consecutive pyramid scales |
| `min_size` / `max_size` | 25 / 250 | Smallest and largest image side in the pyramid |
| `niter` | 1000 | Training iterations per scale |
| `lr_g` / `lr_d` | 5e-4 | Learning rates (decay by `gamma = 0.1` at iteration 1600) |
| `Gsteps` / `Dsteps` | 3 / 3 | Generator and discriminator updates per iteration |
| `alpha` | 10 | Weight of the reconstruction loss |
| `lambda_grad` | 0.1 | Gradient penalty weight (WGAN-GP) |
| `noise_amp` | 0.1 | Initial noise amplitude |
| `nfc` / `min_nfc` | 32 / 32 | Feature channels, doubled every 4 scales (capped at 128) |
| `ker_size` / `num_layer` | 3 / 5 | Convolution kernel and depth (11 x 11 receptive field) |
| `padd_size` | 0 | Convolution padding; zero-padding is applied around inputs |
| `beta1` | 0.5 | Adam parameter |

The number of scales is computed automatically so that the coarsest image reaches `min_size`.

## Experiments and results

### Original SinGAN

Real vs generated images at several scales, and random samples generated from noise (`Output/`):

<p align="center">
  <img src="plots/summary_scales_real_vs_fake_etretat.png" width="80%" alt="Real vs fake across scales, Etretat">
</p>

<p align="center">
  <img src="Output/etretat/etretat_singan_samples.png" width="45%" alt="Generated samples, Etretat">
  <img src="Output/tajmahal/tajmahal_singan_samples.png" width="45%" alt="Generated samples, Taj Mahal">
</p>

<p align="center">
  <img src="Output/zebra/zebra_singan_samples.png" width="60%" alt="Generated samples, zebra">
</p>

### Hyperparameters

The effect of the training hyperparameters (learning rate, scale factor, number of scales) is measured with SIFID. Learning rate comparison:

<p align="center">
  <img src="plots/comparison_learning_rate.png" width="45%" alt="Learning rate comparison">
  <img src="plots/learning_rate.png" width="45%" alt="Learning rate">
</p>

### Boundary conditions: zero vs circular padding

Circular padding keeps local elements but disrupts the global structure of the scene.

<p align="center">
  <img src="plots/summary_scales_real_vs_fake_circular_paddingetretat.png" width="80%" alt="Circular padding, Etretat">
</p>

<p align="center">
  <img src="plots/summary_scales_real_vs_fake_circular_paddingtajmahal.png" width="45%" alt="Circular padding, Taj Mahal">
  <img src="plots/summary_scales_real_vs_fake_circular_paddingzebra.png" width="45%" alt="Circular padding, zebra">
</p>

### Alternative losses: Fréchet vs Nearest Neighbour patch loss

Real image and generated images across scales for the two explicit losses:

<p align="center">
  <img src="plots/summary_scales_real_vs_models_etretat.png" width="80%" alt="Real vs Frechet vs NNPL, Etretat">
</p>

<p align="center">
  <img src="plots/summary_scales_real_vs_models_tajmahal.png" width="80%" alt="Real vs Frechet vs NNPL, Taj Mahal">
</p>

Removing the discriminator network reduces the training cost per scale while keeping the visual quality high. The comparison is qualitative (figures above) and based on SIFID curves during training; see the poster for the discussion.

## Notes and limitations

- Evaluation relies on SIFID and on visual inspection of a few images (Etretat, Taj Mahal, zebra, balloons, Colosseum); there is no large-scale quantitative benchmark.
- SIFID is computed on early Inception features (64 dimensions) and on a single image per scale, so it should be read as a training monitor rather than an absolute quality score.
- `main.py` runs the original training only. The alternative losses live in the notebook and are not yet exposed as command-line options.
- `models.py` loads InceptionV3 with `pretrained=True`, which is deprecated in recent torchvision versions (a warning is printed; it may need to be replaced by the `weights=` argument).
- `torch.autograd.set_detect_anomaly(True)` is enabled in the training loop for debugging and slows training; disable it for long runs.
- Trained models (`TrainedModels/`) are not versioned in this repository.

## References

- T. R. Shaham, T. Dekel, T. Michaeli. *SinGAN: Learning a Generative Model from a Single Natural Image.* ICCV 2019. https://arxiv.org/abs/1905.01164
- A. Shocher. Image resizer used in `imresize.py`: https://github.com/assafshocher/resizer
