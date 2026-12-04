"""Run the SD1.5 reference comparison on one archived prompt and seed."""
import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline

ROOT = Path(__file__).resolve().parents[1]


def pool(x, scale):
    return F.avg_pool2d(x, scale, scale)


@torch.inference_mode()
def sample(pipe, noise, positive, negative, steps, cfg, scale=1, theta=0., ug_eta=.6):
    scheduler = pipe.scheduler
    scheduler.set_timesteps(steps, device=noise.device)
    x = noise.clone() * scheduler.init_noise_sigma
    embeds = torch.cat([negative, positive])
    if scheduler.config.prediction_type != 'epsilon':
        raise ValueError('UG sampler requires epsilon prediction')
    alphas = scheduler.alphas_cumprod.to(device=x.device, dtype=torch.float32)
    logsnr = (alphas / (1 - alphas).clamp_min(1e-12)).log()
    tau = (logsnr[:, None] + 2 * math.log(scale) - logsnr[None, :]).abs().argmin(1)
    invp = (alphas + (1 - alphas) / scale**2).rsqrt()
    for i, t in enumerate(scheduler.timesteps):
        inp = scheduler.scale_model_input(torch.cat([x, x]), t)
        eps = pipe.unet(inp, t, encoder_hidden_states=embeds, return_dict=False)[0]
        if theta and scale > 1 and i < math.ceil(steps * ug_eta):
            low = pool(x, scale) * invp[int(t)].to(x.dtype)
            low_t = tau[int(t)]
            low_inp = scheduler.scale_model_input(torch.cat([low, low]), low_t)
            low_eps = pipe.unet(low_inp, low_t, encoder_hidden_states=embeds, return_dict=False)[0]
            correction = low_eps / scale - pool(eps, scale)
            eps = eps + theta * F.interpolate(correction, scale_factor=scale, mode='nearest')
        uncond, cond = eps.chunk(2)
        eps = uncond + cfg * (cond - uncond)
        x = scheduler.step(eps, t, x, eta=0., return_dict=False)[0]
    return x


@torch.inference_mode()
def decode(pipe, x):
    pixels = pipe.vae.decode(x / pipe.vae.config.scaling_factor, return_dict=False)[0]
    if not torch.isfinite(pixels).all():
        raise RuntimeError('Non-finite decoded image')
    return pipe.image_processor.postprocess(pixels, output_type='pil')[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", default="evaluation_0000_s0")
    parser.add_argument("--eta", type=float, default=0.3)
    parser.add_argument("--out", type=Path, default=Path("outputs/sd15"))
    args = parser.parse_args()
    if not 0 <= args.eta <= 1:
        parser.error("--eta must be between zero and one")
    config = json.loads((ROOT / "configs/sd15_main.json").read_text())[0]
    splits = json.loads((ROOT / "configs/dpg_split.json").read_text())["splits"]
    samples = {row["id"]: row for row in config["samples"]}
    if args.id not in samples:
        parser.error("Unknown evaluation sample ID")
    row = samples[args.id]
    prompts = {item["prompt_id"]: item["prompt"] for item in splits["evaluation"]}
    settings = config["sampling"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipe = StableDiffusionPipeline.from_pretrained(
        settings["model"], revision=settings["revision"], variant="fp16",
        torch_dtype=torch.float16, use_safetensors=True,
        safety_checker=None, requires_safety_checker=False,
    ).to("cuda")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config, clip_sample=False)
    pipe.enable_vae_tiling()
    with torch.inference_mode():
        positive, negative = pipe.encode_prompt(prompts[row["prompt_id"]], "cuda", 1, True, negative_prompt="")
        noise = torch.randn((1, 4, settings["height"] // 8, settings["width"] // 8),
                            generator=torch.Generator().manual_seed(row["seed"])).to("cuda", torch.float16)
        args.out.mkdir(parents=True, exist_ok=True)
        for name, theta in [("no_ug", 0), (f"ug_eta{args.eta:g}", 1)]:
            latent = sample(pipe, noise, positive, negative, settings["steps"], settings["cfg"],
                            scale=settings["scale"], theta=theta, ug_eta=args.eta)
            decode(pipe, latent).save(args.out / f"{args.id}_{name}.png")


if __name__ == "__main__":
    main()
