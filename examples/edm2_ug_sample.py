"""Sample EDM2 with and without Upsample Guidance.

This script keeps the cloned NVLabs/edm2 code untouched and imports it as a
local dependency.  The EDM sampler predicts a denoised image D(x, sigma), so UG
is applied to the EDM derivative/noise term (x - D) / sigma.
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
EDM2_ROOT = ROOT / "edm2"
if not EDM2_ROOT.exists():
    raise FileNotFoundError(f"Missing EDM2 checkout: {EDM2_ROOT}")
sys.path.insert(0, str(EDM2_ROOT))

import dnnlib  # noqa: E402
from generate_images import StackedRandomGenerator, config_presets  # noqa: E402
from training.encoders import Encoder, StandardRGBEncoder  # noqa: E402


def parse_int_list(text: str) -> list[int]:
    values: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            values.extend(range(int(lo), int(hi) + 1))
        else:
            values.append(int(part))
    return values


def parse_class_list(text: str) -> list[int | None]:
    if text.strip().lower() in {"-1", "none", "random"}:
        return [None]
    values: list[int | None] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if part.lower() in {"-1", "none", "random"}:
            values.append(None)
        elif "-" in part:
            lo, hi = part.split("-", 1)
            values.extend(range(int(lo), int(hi) + 1))
        else:
            values.append(int(part))
    return values


def make_sample_specs(
    class_indices: list[int | None],
    seeds_text: str | None,
    random_seeds_per_class: int,
) -> tuple[list[tuple[int | None, int]], list[int], bool]:
    if seeds_text:
        seeds = parse_int_list(seeds_text)
        return [(class_idx, seed) for class_idx in class_indices for seed in seeds], seeds, False

    if random_seeds_per_class < 1:
        raise ValueError("--random-seeds-per-class must be >= 1")
    rng = np.random.default_rng()
    sample_specs: list[tuple[int | None, int]] = []
    random_seeds: list[int] = []
    for class_idx in class_indices:
        for _ in range(random_seeds_per_class):
            seed = int(rng.integers(0, 2**31 - 1))
            sample_specs.append((class_idx, seed))
            random_seeds.append(seed)
    return sample_specs, random_seeds, True


def next_numbered_figure_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    marker = "_comparison"
    stem = path.stem
    base_stem = stem[: stem.index(marker) + len(marker)] if marker in stem else stem
    pattern = re.compile(rf"^{re.escape(base_stem)}_(\d+){re.escape(path.suffix)}$")
    max_index = 0
    for candidate in path.parent.iterdir():
        match = pattern.match(candidate.name)
        if match:
            max_index = max(max_index, int(match.group(1)))
    return path.with_name(f"{base_stem}_{max_index + 1:03d}{path.suffix}")


def load_model(
    net: str,
    device: torch.device,
    cache_dir: Path,
) -> tuple[torch.nn.Module, Encoder]:
    dnnlib.util.set_cache_dir(str(cache_dir))
    with dnnlib.util.open_url(net, verbose=True) as f:
        data = pickle.load(f)
    net_obj = data["ema"].eval().requires_grad_(False).to(device)
    encoder = data.get("encoder", None)
    if encoder is None:
        encoder = StandardRGBEncoder()
    encoder.init(device)
    return net_obj, encoder


def make_labels(
    net: torch.nn.Module,
    rnd: StackedRandomGenerator,
    requested_classes: list[int | None],
    device: torch.device,
) -> tuple[torch.Tensor | None, list[int | None]]:
    if net.label_dim == 0:
        return None, [None] * len(requested_classes)
    random_classes = rnd.randint(net.label_dim, size=[len(requested_classes)], device=device)
    labels = torch.zeros([len(requested_classes), net.label_dim], device=device)
    resolved_classes: list[int | None] = []
    for idx, class_idx in enumerate(requested_classes):
        resolved_class = int(random_classes[idx].item()) if class_idx is None else int(class_idx)
        if resolved_class < 0 or resolved_class >= net.label_dim:
            raise ValueError(f"class index {resolved_class} is outside [0, {net.label_dim - 1}]")
        labels[idx, resolved_class] = 1
        resolved_classes.append(resolved_class)
    return labels, resolved_classes


def downsample(x: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return x
    return F.avg_pool2d(x, kernel_size=scale, stride=scale)


def upsample(x: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return x
    return F.interpolate(x, scale_factor=scale, mode="nearest")


def denoise_edm(
    net: torch.nn.Module,
    x: torch.Tensor,
    sigma: torch.Tensor,
    labels: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    return net(x, sigma, labels).to(dtype)


def edm_sampler_with_optional_ug(
    net: torch.nn.Module,
    noise: torch.Tensor,
    labels: torch.Tensor | None,
    *,
    scale: int = 1,
    ug_scale: float = 0.0,
    ug_stop_frac: float = 1.0,
    num_steps: int = 32,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    S_churn: float = 0.0,
    S_min: float = 0.0,
    S_max: float = float("inf"),
    S_noise: float = 1.0,
    dtype: torch.dtype = torch.float32,
    randn_like=torch.randn_like,
) -> torch.Tensor:
    step_indices = torch.arange(num_steps, dtype=dtype, device=noise.device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    def derivative(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        sigma_batch = sigma.expand(x.shape[0])
        denoised = denoise_edm(net, x, sigma_batch, labels, dtype=dtype)
        d_high = (x - denoised) / sigma

        if ug_scale == 0 or scale == 1 or sigma <= sigma_min:
            return d_high

        progress = float((sigma_max - sigma.item()) / (sigma_max - sigma_min))
        if progress > ug_stop_frac:
            return d_high

        x_low = downsample(x, scale)
        labels_low = labels
        sigma_low = (sigma / scale).clamp(min=sigma_min)
        sigma_low_batch = sigma_low.expand(x_low.shape[0])
        denoised_low = denoise_edm(net, x_low, sigma_low_batch, labels_low, dtype=dtype)
        d_low = (x_low - denoised_low) / sigma_low

        guidance = upsample(d_low / scale, scale) - upsample(downsample(d_high, scale), scale)
        return d_high + ug_scale * guidance

    x_next = noise.to(dtype) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next

        if S_churn > 0 and S_min <= t_cur <= S_max:
            gamma = min(S_churn / num_steps, np.sqrt(2) - 1)
            t_hat = t_cur + gamma * t_cur
            x_hat = x_cur + (t_hat**2 - t_cur**2).sqrt() * S_noise * randn_like(x_cur)
        else:
            t_hat = t_cur
            x_hat = x_cur

        d_cur = derivative(x_hat, t_hat)
        x_next = x_hat + (t_next - t_hat) * d_cur

        if i < num_steps - 1:
            d_prime = derivative(x_next, t_next)
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

    return x_next


def decode_uint8(latents: torch.Tensor, encoder: Encoder) -> np.ndarray:
    images = encoder.decode(latents).permute(0, 2, 3, 1).cpu().numpy()
    return images


def save_images(
    images: dict[str, np.ndarray],
    sample_names: list[str],
    outdir: Path,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for variant, batch in images.items():
        variant_dir = outdir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        for sample_name, image in zip(sample_names, batch):
            PIL.Image.fromarray(image, "RGB").save(variant_dir / f"{sample_name}.png")


def make_figure(
    images: dict[str, np.ndarray],
    row_labels: list[str],
    outpath: Path,
    trained_res: int,
    high_res: int,
) -> None:
    titles = {
        "trained": f"EDM2 native {trained_res}x{trained_res}",
        "no_ug": f"{high_res}x{high_res} without UG",
        "ug": f"{high_res}x{high_res} with UG",
    }
    variants = ["trained", "no_ug", "ug"]
    rows = len(row_labels)
    cols = len(variants)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.35 * rows), squeeze=False)
    for row, row_label in enumerate(row_labels):
        for col, variant in enumerate(variants):
            ax = axes[row][col]
            image = images[variant][row]
            if variant == "trained":
                image = np.array(PIL.Image.fromarray(image).resize((high_res, high_res), PIL.Image.Resampling.NEAREST))
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(titles[variant], fontsize=11)
            if col == 0:
                ax.set_ylabel(row_label, fontsize=10)
    fig.tight_layout(pad=1.0)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=200, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    cache_dir = ROOT / "cache" / "dnnlib"
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = ROOT / outdir

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    if not args.allow_latent_presets and not args.preset.startswith("edm2-img64"):
        raise ValueError(
            "This UG experiment is intended for pixel-space EDM2 img64 presets. "
            "Pass --allow-latent-presets only if you intentionally want latent EDM2 img512."
        )

    preset = config_presets[args.preset]
    net, encoder = load_model(preset.net, device=device, cache_dir=cache_dir)
    trained_res = int(net.img_resolution)
    high_res = trained_res * args.scale

    class_indices = parse_class_list(args.class_idx)
    sample_specs, seeds, randomized_seeds = make_sample_specs(
        class_indices,
        args.seeds,
        args.random_seeds_per_class,
    )
    sample_seeds = [seed for _class_idx, seed in sample_specs]
    requested_classes = [class_idx for class_idx, _seed in sample_specs]

    rnd_labels = StackedRandomGenerator(device, sample_seeds)
    rnd_noise = StackedRandomGenerator(device, sample_seeds)
    rnd_churn_trained = StackedRandomGenerator(device, sample_seeds)
    rnd_churn_no_ug = StackedRandomGenerator(device, sample_seeds)
    rnd_churn_ug = StackedRandomGenerator(device, sample_seeds)

    labels, resolved_classes = make_labels(net, rnd_labels, requested_classes, device)
    if labels is not None:
        labels = labels.to(device)
    row_labels = [f"class {class_idx}, seed {seed}" for class_idx, seed in zip(resolved_classes, sample_seeds)]
    sample_names = [f"class{class_idx:03d}_seed{seed:06d}" for class_idx, seed in zip(resolved_classes, sample_seeds)]

    noise_high = rnd_noise.randn(
        [len(sample_specs), net.img_channels, high_res, high_res],
        device=device,
        dtype=torch.float32,
    )
    # avg_pool over m^2 independent N(0, 1) pixels has std 1/m.
    # Multiplying by m gives the matched trained-resolution x_T.
    noise_trained = downsample(noise_high, args.scale) * args.scale

    print(f"Preset: {args.preset}")
    print(f"Seeds: {seeds}")
    if randomized_seeds:
        print("Seeds were randomized because --seeds was omitted.")
    print(f"Class indices: {resolved_classes}")
    print("Initial noise: trained-res noise = scale * avgpool(high-res noise)")
    print(f"Sampling {trained_res}x{trained_res}, {high_res}x{high_res} without UG, and {high_res}x{high_res} with UG")

    with torch.inference_mode():
        trained_latents = edm_sampler_with_optional_ug(
            net,
            noise_trained,
            labels,
            scale=1,
            ug_scale=0,
            num_steps=args.steps,
            dtype=torch.float32,
            randn_like=rnd_churn_trained.randn_like,
        )
        no_ug_latents = edm_sampler_with_optional_ug(
            net,
            noise_high,
            labels,
            scale=args.scale,
            ug_scale=0,
            num_steps=args.steps,
            dtype=torch.float32,
            randn_like=rnd_churn_no_ug.randn_like,
        )
        ug_latents = edm_sampler_with_optional_ug(
            net,
            noise_high,
            labels,
            scale=args.scale,
            ug_scale=args.ug_scale,
            ug_stop_frac=args.ug_stop_frac,
            num_steps=args.steps,
            dtype=torch.float32,
            randn_like=rnd_churn_ug.randn_like,
        )

    images = {
        "trained": decode_uint8(trained_latents, encoder),
        "no_ug": decode_uint8(no_ug_latents, encoder),
        "ug": decode_uint8(ug_latents, encoder),
    }
    save_images(images, sample_names, outdir)

    figure_path = next_numbered_figure_path(outdir / args.figure)
    make_figure(images, row_labels, figure_path, trained_res=trained_res, high_res=high_res)
    print(f"Saved individual images under: {outdir}")
    print(f"Saved figure: {figure_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", default="edm2-img64-s-fid", choices=sorted(config_presets.keys()))
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds or ranges. Omit to randomize per row.")
    parser.add_argument("--random-seeds-per-class", type=int, default=1)
    parser.add_argument(
        "--class-idx",
        default="281",
        help="ImageNet class index/list/range, e.g. 281 or 281,207,130. Use -1 for random labels.",
    )
    parser.add_argument("--scale", type=int, default=2, help="Resolution multiplier for high-res sampling.")
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--ug-scale", type=float, default=1.3)
    parser.add_argument("--ug-stop-frac", type=float, default=1.0)
    parser.add_argument("--outdir", default="outputs/edm2_ug")
    parser.add_argument("--figure", default="edm2_ug_comparison.png")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-latent-presets", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
