# Optional latent-space example

Pooling VAE latents can introduce visible grid and color artifacts after decoding. For SD1.5, use θ = 1 and apply UG during the first 9 of 30 DDIM steps (η = 0.3, CFG 7.5). The default schedule in the paper applied UG for 18 steps (η = 0.6). The shorter window was selected on 64 tuning prompts and then evaluated on the held-out prompts. SDXL used θ = 1, η = 0.6, DDIM25 and CFG 5.

Install `transformers` for the text encoder. This example uses CUDA and fp16. It takes the prompt and both generation settings from the released benchmark files.

```bash
python examples/sample_sd15.py --id evaluation_0000_s0
```

Outputs are written under `outputs/sd15/`. Use `--eta 0.6` to run the original default. See the [reproducibility guide](reproducibility.md) for the complete benchmark and software versions.
