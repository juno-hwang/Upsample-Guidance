# Upsample Guidance

Upsample Guidance (UG) uses a pretrained pixel-space diffusion model to generate above its training resolution. Sampling starts from high-resolution Gaussian noise. At each step, the same denoiser also sees a block-averaged version of the current image at a noise level matched to the smaller grid. UG uses that prediction to correct the coarse structure while the high-resolution prediction supplies the detail.

![Pixel-space DDPM comparisons. CelebA-HQ and four CIFAR-10 examples are shown at native resolution, at twice the resolution without UG, and at twice the resolution with UG.](assets/pixel-space.png)

The CelebA-HQ row comes from the runnable example below (seed 0). The CIFAR-10 truck, ship, horse and airplane come from Fig. 7. Their positions are fixed across columns. The high-resolution runs share initial noise, and the native sample uses its normalized block average.

## Run the CelebA-HQ example

```bash
python -m pip install -r requirements.txt
python sample_celeba.py --seed 0
```

The command saves `native.png`, `no_ug.png` and `ug.png` under `outputs/celeba/`. To change the correction strength while keeping the same starting noise, rerun with the same seed, a different `--theta` and a separate `--out` directory.

## Pixel-space settings

For 2× sampling, start with guidance active at every step (η = 1). In pixel space, block means are averages of RGB intensities, so the coarse prediction has a direct interpretation throughout denoising.

| Model | Sampling | Guidance strength θ |
|---|---|---|
| CelebA-HQ DDPM | 256 → 512 pixels per side, 25 DDIM steps | 1.3 in the example and near the minimum of the 30k-image FID sweep |
| CIFAR-10 DDPM | 32 → 64, 1,000 DDPM steps | 1.3 in the qualitative comparison |
| ImageNet EDM2 | 64 → 128, Heun solver | 1.3 in the qualitative comparison |
| ImageNet DeCo-XL | 256 → 512, 30 Euler steps | Lowest measured FID at 1.2 for epoch 320 and 1.3 for epoch 800 |

[ImageNet commands and full sampling settings](docs/sampling.md) · [Paper tables, checkpoint revisions, prompts and seeds](docs/reproducibility.md)

## Latent-space example

DreamShaper uses a nonlinear VAE. For the paper’s 640×640 to 1280×1280 examples, guidance was active for the first 60% of steps (θ = 1, η = 0.6). Each column below uses one prompt from Fig. A1: a hedgehog holding a calculator, an android reading a book, or a castle with a rainbow.

![DreamShaper generates the same three prompts at 1280×1280 without UG in the top row and with early-step UG in the bottom row.](assets/dreamshaper.jpg)

[Run the optional SD1.5 example](docs/latent.md)
