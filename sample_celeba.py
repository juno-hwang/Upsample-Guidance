"""Paired CelebA-HQ pixel-space sampling using the paper's deterministic DDIM loop."""
import argparse
from pathlib import Path

import torch
from diffusers import DDIMScheduler, UNet2DModel
from PIL import Image

from guidance import block_mean, guided_epsilon, scale_schedule


MODEL = "google/ddpm-ema-celebahq-256"
REVISION = "4cb6117472e6e4f45c5afe606b101858c27c3802"


@torch.inference_mode()
def denoise(model, scheduler, initial, theta, scale=2):
    x = initial
    alpha = scheduler.alphas_cumprod.to(x.device)
    tau, normalization = scale_schedule(alpha, scale)
    times = scheduler.timesteps.tolist()
    for i, t in enumerate(times):
        eps = model(x, t).sample
        if theta:
            low = block_mean(x, scale) * normalization[t]
            eps = guided_epsilon(eps, model(low, tau[t]).sample, scale, theta)
        x0 = ((x - (1 - alpha[t]).sqrt() * eps) / alpha[t].sqrt()).clamp(-1, 1)
        # The archived sampler uses alpha[0] for the final update as well.
        prev = times[i + 1] if i + 1 < len(times) else 0
        x = alpha[prev].sqrt() * x0 + (1 - alpha[prev]).sqrt() * eps
    rgb = ((x[0].permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1) * 255).byte()
    return Image.fromarray(rgb.cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--theta", type=float, default=1.3)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("outputs/celeba"))
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000:
        parser.error("--steps must be between 1 and 1000")
    model = UNet2DModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=False).eval().to(args.device)
    scheduler = DDIMScheduler.from_pretrained(MODEL, revision=REVISION)
    scheduler.set_timesteps(args.steps)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    noise = torch.randn((1, 3, 512, 512), generator=generator).to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, initial, theta in (
        ("native", 2 * block_mean(noise, 2), 0),
        ("no_ug", noise, 0),
        ("ug", noise, args.theta),
    ):
        dest = args.out / f"{name}.png"
        denoise(model, scheduler, initial, theta).save(dest)
        print(dest, flush=True)


if __name__ == "__main__":
    main()
