# Upsample Guidance: Scaling Diffusion Models without Retraining

Upsample Guidance (UG) uses a pretrained pixel-space diffusion model to generate above its training resolution. Sampling starts from high-resolution Gaussian noise. At each step, the same denoiser also sees a block-averaged version of the current image at a noise level matched to the smaller grid. UG uses that prediction to correct the coarse structure while the high-resolution prediction supplies the detail.

![Selected native, unguided and UG samples from four pixel-space models. Each subject stays in the same grid position across conditions.](assets/pixel-space.png)

These 22 examples were selected for visible changes in coarse structure. Compare the same grid position across each row: a truck cab on CIFAR-10, the head of a lion on EDM2, or a fire engine on DeCo-XL. The first CelebA-HQ face is the seed-0 example below. The other faces come from the archived guidance sweep, and the CIFAR-10 and ImageNet examples come from Figs. 7 and 8.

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

DreamShaper uses a nonlinear VAE. We applied UG during the first 60% of denoising steps (θ = 1, η = 0.6). The ten prompt pairs below were selected for visible differences in subject count or composition. Batman and an astronaut riding a horse on the Moon open the upper and lower groups, respectively. Both were generated for this gallery. The other eight pairs come from Figs. A1 and 7.

![Ten selected DreamShaper prompt pairs, with No UG above UG in each group. The first column features Batman in the upper group and a lunar horseback rider in the lower group.](assets/dreamshaper.jpg)

[Gallery prompts and seeds](docs/latent.md#dreamshaper-gallery) · [Run the optional SD1.5 example](docs/latent.md)
