# Upsample Guidance

Generate at twice a pixel-space diffusion model’s training resolution using its pretrained denoiser. Sampling starts from high-resolution noise and follows one trajectory. At each step, a second prediction on block-averaged pixels guides the coarse structure.

![CelebA-HQ seed 0, from left to right: native 256×256, unguided 512×512, and guided 512×512](assets/celeba-seed0.png)

**CelebA-HQ, seed 0.** Left to right: native 256×256, unguided 512×512, and UG 512×512. Both 512×512 runs start from identical noise. The native run uses its normalized block average.

```bash
python -m pip install -r requirements.txt
python sample_celeba.py --seed 0
```

The example writes three PNGs to `outputs/celeba/`. It uses 25 DDIM steps and guidance strength `--theta 1.3` throughout sampling.

[Pixel-model settings and ImageNet examples](docs/sampling.md) · [Paper tables and reproducibility data](docs/reproducibility.md) · [Optional latent-model example](docs/latent.md)
