# Optional latent-space example

Pooling VAE latents can introduce visible grid and color artifacts after decoding. For SD1.5, use θ = 1 and apply UG during the first 9 of 30 DDIM steps (η = 0.3, CFG 7.5). The default schedule in the paper applied UG for 18 steps (η = 0.6). The shorter window was selected on 64 tuning prompts and then evaluated on the held-out prompts. SDXL used θ = 1, η = 0.6, DDIM25 and CFG 5.

Install `transformers` for the text encoder. This example uses CUDA and fp16. It takes the prompt and both generation settings from the released benchmark files.

```bash
python examples/sample_sd15.py --id evaluation_0000_s0
```

Outputs are written under `outputs/sd15/`. Use `--eta 0.6` to run the original default. See the [reproducibility guide](reproducibility.md) for the complete benchmark and software versions.

## DreamShaper gallery

The two new README examples use DreamShaper 8 at revision `a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917`, fp16, 30 deterministic DDIM steps and CFG 7.5. For each prompt, both conditions start from the same CPU-seeded float32 Gaussian tensor cast to fp16 and use the same conditioning. UG uses 2× block averaging, θ = 1 and η = 0.6. We selected the displayed pairs after viewing multiple seeds. [DreamShaper 8 checkpoint](https://huggingface.co/Lykon/dreamshaper-8/tree/a7e52b98680b1ba8ff7bce97c7f9f2e2e5337917)

| Example | Resolution | Seed | Prompt |
|---|---|---:|---|
| Batman | 1280×1280 | 12 | Batman standing alone on a stone gargoyle high above Gotham City at night, full body, black cowl with pointed ears and a sweeping black cape, yellow utility belt, moonlit city skyline in the background, dramatic comic book illustration |
| Lunar horseback rider | 1280×1280 | 83 | A wide shot of an astronaut riding a white horse on the Moon, rider seated in the saddle wearing a white spacesuit and a reflective space helmet, side view of the entire horse and rider, gray lunar craters, Earth in the black sky, detailed science fiction illustration |

Both examples used an empty negative prompt.
