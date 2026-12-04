"""Sample DeCo with and without Upsample Guidance.

This is a standalone class-to-image sampler for the official DeCo checkpoint.
It bypasses the Lightning CLI so the existing conda environment does not need
DeCo's training-time dependencies installed.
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
DECO_ROOT = ROOT / "DeCo"
if not DECO_ROOT.exists():
    raise FileNotFoundError(f"Missing DeCo checkout: {DECO_ROOT}")
sys.path.insert(0, str(DECO_ROOT))

from src.models.transformer.dit_c2i_DeCo import PixNerDiT  # noqa: E402


HF_REPO = "zehongma/DeCo"
DEFAULT_CKPT = "imagenet256_epoch800.ckpt"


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


def downsample(x: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return x
    return F.avg_pool2d(x, kernel_size=scale, stride=scale)


def upsample(x: torch.Tensor, scale: int) -> torch.Tensor:
    if scale == 1:
        return x
    return F.interpolate(x, scale_factor=scale, mode="nearest")


def make_labels(
    requested_classes: list[int | None],
    seeds: list[int],
    device: torch.device,
    num_classes: int = 1000,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    resolved: list[int] = []
    for class_idx, seed in zip(requested_classes, seeds):
        if class_idx is None:
            rng = np.random.default_rng(seed)
            class_idx = int(rng.integers(0, num_classes))
        if class_idx < 0 or class_idx >= num_classes:
            raise ValueError(f"class index {class_idx} is outside [0, {num_classes - 1}]")
        resolved.append(int(class_idx))
    cond = torch.tensor(resolved, dtype=torch.long, device=device)
    uncond = torch.full_like(cond, fill_value=num_classes)
    return cond, uncond, resolved


def make_noise(
    seeds: list[int],
    shape: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    channels, height, width = shape
    batches = []
    for seed in seeds:
        gen = torch.Generator(device=device).manual_seed(int(seed) % (1 << 32))
        batches.append(torch.randn([channels, height, width], generator=gen, device=device))
    return torch.stack(batches, dim=0)


def download_checkpoint(filename: str, cache_dir: Path) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / filename
    if path.exists():
        return path
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to download DeCo checkpoints") from exc
    downloaded = hf_hub_download(
        repo_id=HF_REPO,
        filename=filename,
        cache_dir=str(cache_dir),
        local_dir=str(cache_dir),
        revision="e8eec86604cee226c28fbf365d38f3e36bd77ee6",
    )
    return Path(downloaded)


def load_deco_model(
    ckpt_path: Path,
    device: torch.device,
    precision: str,
) -> PixNerDiT:
    model = PixNerDiT(
        in_channels=3,
        patch_size=16,
        num_groups=16,
        hidden_size=1152,
        hidden_size_x=32,
        num_blocks=31,
        num_cond_blocks=28,
        nerf_mlpratio=2,
        num_classes=1000,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    model_state = model.state_dict()
    prefixes = ["ema_denoiser.", "denoiser.", "model.ema_denoiser.", "model.denoiser.", ""]
    best_prefix = ""
    best_count = -1
    for prefix in prefixes:
        count = sum((prefix + key) in state_dict for key in model_state)
        if count > best_count:
            best_count = count
            best_prefix = prefix
    filtered = {}
    for key, value in model_state.items():
        source_key = best_prefix + key
        if source_key in state_dict:
            filtered[key] = state_dict[source_key]
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if len(filtered) == 0:
        raise RuntimeError(f"No DeCo denoiser weights found in {ckpt_path}")
    print(f"Loaded {len(filtered)}/{len(model_state)} tensors with prefix '{best_prefix}'")
    if missing:
        print(f"Missing tensors: {len(missing)}")
    if unexpected:
        print(f"Unexpected tensors: {len(unexpected)}")

    model.eval().requires_grad_(False)
    if precision == "bf16":
        model = model.to(device=device, dtype=torch.bfloat16)
    elif precision == "fp16":
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    return model


def shift_respace(t: torch.Tensor, shift: float) -> torch.Tensor:
    return t / (t + (1 - t) * shift)


def cfg_velocity(
    model: PixNerDiT,
    x: torch.Tensor,
    t: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    guidance: float,
    guidance_interval_min: float,
    guidance_interval_max: float,
) -> torch.Tensor:
    batch = x.shape[0]
    cfg_x = torch.cat([x, x], dim=0)
    cfg_t = t.repeat(2)
    cfg_y = torch.cat([uncond, cond], dim=0)
    out = model(cfg_x, cfg_t, cfg_y)
    out_uncond, out_cond = out.chunk(2, dim=0)
    if t[0] > guidance_interval_min and t[0] <= guidance_interval_max:
        return out_uncond + guidance * (out_cond - out_uncond)
    return out_cond.reshape(batch, *out_cond.shape[1:])


def flow_low_time_and_scale(t: torch.Tensor, scale: int) -> tuple[torch.Tensor, torch.Tensor]:
    # High-res x_t = t*x + (1-t)*n. After avgpool, the noise std is 1/scale.
    # Rescale the low-res tensor so it matches a standard linear-flow input at tau.
    denom = 1 - t + scale * t
    tau = (scale * t / denom).clamp(0, 1)
    input_scale = scale / denom
    return tau, input_scale


def low_velocity_to_high_downsampled(
    x_low: torch.Tensor,
    v_low: torch.Tensor,
    t: torch.Tensor,
    scale: int,
) -> torch.Tensor:
    # Convert a low-res linear-flow velocity x_low_data - z_unit to the
    # downsampled high-res velocity x_low_data - z_unit/scale.
    denom = t + (1 - t) / scale
    z_unit = (x_low - t.view(-1, 1, 1, 1) * v_low) / denom.view(-1, 1, 1, 1).clamp_min(1e-6)
    return v_low + (1 - 1 / scale) * z_unit


def sample_deco(
    model: PixNerDiT,
    noise: torch.Tensor,
    cond: torch.Tensor,
    uncond: torch.Tensor,
    *,
    scale: int,
    ug_scale: float,
    ug_stop_frac: float,
    num_steps: int,
    guidance: float,
    guidance_interval_min: float,
    guidance_interval_max: float,
    timeshift: float,
    precision: str,
) -> torch.Tensor:
    device = noise.device
    dtype = noise.dtype
    last_step = 1.0 / num_steps
    steps = torch.linspace(0.0, 1 - last_step, num_steps, device=device, dtype=dtype)
    steps = torch.cat([steps, torch.ones([1], device=device, dtype=dtype)], dim=0)
    steps = shift_respace(steps, timeshift)

    x = noise
    autocast_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(precision, torch.float32)
    with torch.autocast(device_type="cuda", dtype=autocast_dtype, enabled=(device.type == "cuda" and precision != "fp32")):
        for t_cur, t_next in zip(steps[:-1], steps[1:]):
            t = t_cur.repeat(x.shape[0])
            dt = t_next - t_cur
            v_high = cfg_velocity(
                model,
                x,
                t,
                cond,
                uncond,
                guidance=guidance,
                guidance_interval_min=guidance_interval_min,
                guidance_interval_max=guidance_interval_max,
            )
            if ug_scale != 0 and scale > 1 and t_cur < ug_stop_frac:
                x_low = downsample(x, scale)
                tau, input_scale = flow_low_time_and_scale(t, scale)
                v_low = cfg_velocity(
                    model,
                    x_low * input_scale.view(-1, 1, 1, 1),
                    tau,
                    cond,
                    uncond,
                    guidance=guidance,
                    guidance_interval_min=guidance_interval_min,
                    guidance_interval_max=guidance_interval_max,
                )
                v_low_matched = low_velocity_to_high_downsampled(x_low, v_low, t, scale)
                guidance_term = upsample(v_low_matched, scale) - upsample(downsample(v_high, scale), scale)
                v_high = v_high + ug_scale * guidance_term
            x = x + v_high * dt
    return x


def decode_uint8(x: torch.Tensor) -> np.ndarray:
    x = torch.clip((x.float() + 1) * 127.5 + 0.5, 0, 255).to(torch.uint8)
    return x.permute(0, 2, 3, 1).cpu().numpy()


def save_images(images: dict[str, np.ndarray], sample_names: list[str], outdir: Path) -> None:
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
    variants = ["trained", "no_ug", "ug"]
    titles = {
        "trained": f"DeCo native {trained_res}x{trained_res}",
        "no_ug": f"{high_res}x{high_res} without UG",
        "ug": f"{high_res}x{high_res} with UG",
    }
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
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = ROOT / outdir

    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else download_checkpoint(
        args.ckpt_name,
        ROOT / "cache" / "huggingface" / "deco",
    )
    model = load_deco_model(ckpt_path, device=device, precision=args.precision)

    class_indices = parse_class_list(args.class_idx)
    sample_specs, seeds, randomized_seeds = make_sample_specs(class_indices, args.seeds, args.random_seeds_per_class)
    sample_seeds = [seed for _class_idx, seed in sample_specs]
    requested_classes = [class_idx for class_idx, _seed in sample_specs]
    cond, uncond, resolved_classes = make_labels(requested_classes, sample_seeds, device=device)

    trained_res = args.resolution
    high_res = trained_res * args.scale
    batch_size = max(1, args.batch_size)

    print(f"Checkpoint: {ckpt_path}")
    print(f"Seeds: {seeds}")
    if randomized_seeds:
        print("Seeds were randomized because --seeds was omitted.")
    print(f"Class indices: {resolved_classes}")
    print("Initial noise: trained-res noise = scale * avgpool(high-res noise)")
    print(f"Sampling {trained_res}x{trained_res}, {high_res}x{high_res} without UG, and {high_res}x{high_res} with UG")
    print(f"Batch size: {batch_size}")

    image_batches: dict[str, list[np.ndarray]] = {"trained": [], "no_ug": [], "ug": []}
    with torch.inference_mode():
        for start in range(0, len(sample_specs), batch_size):
            end = min(start + batch_size, len(sample_specs))
            chunk_seeds = sample_seeds[start:end]
            chunk_cond = cond[start:end]
            chunk_uncond = uncond[start:end]
            print(f"Sampling rows {start + 1}-{end}/{len(sample_specs)}")

            noise_high = make_noise(chunk_seeds, (3, high_res, high_res), device=device)
            noise_trained = downsample(noise_high, args.scale) * args.scale
            if args.precision == "bf16":
                noise_high = noise_high.to(torch.bfloat16)
                noise_trained = noise_trained.to(torch.bfloat16)
            elif args.precision == "fp16":
                noise_high = noise_high.to(torch.float16)
                noise_trained = noise_trained.to(torch.float16)

            trained = sample_deco(
                model,
                noise_trained,
                chunk_cond,
                chunk_uncond,
                scale=1,
                ug_scale=0.0,
                ug_stop_frac=args.ug_stop_frac,
                num_steps=args.steps,
                guidance=args.guidance,
                guidance_interval_min=args.guidance_interval_min,
                guidance_interval_max=args.guidance_interval_max,
                timeshift=args.timeshift,
                precision=args.precision,
            )
            image_batches["trained"].append(decode_uint8(trained))
            del trained, noise_trained
            if device.type == "cuda":
                torch.cuda.empty_cache()

            no_ug = sample_deco(
                model,
                noise_high,
                chunk_cond,
                chunk_uncond,
                scale=args.scale,
                ug_scale=0.0,
                ug_stop_frac=args.ug_stop_frac,
                num_steps=args.steps,
                guidance=args.guidance,
                guidance_interval_min=args.guidance_interval_min,
                guidance_interval_max=args.guidance_interval_max,
                timeshift=args.timeshift,
                precision=args.precision,
            )
            image_batches["no_ug"].append(decode_uint8(no_ug))
            del no_ug
            if device.type == "cuda":
                torch.cuda.empty_cache()

            ug = sample_deco(
                model,
                noise_high,
                chunk_cond,
                chunk_uncond,
                scale=args.scale,
                ug_scale=args.ug_scale,
                ug_stop_frac=args.ug_stop_frac,
                num_steps=args.steps,
                guidance=args.guidance,
                guidance_interval_min=args.guidance_interval_min,
                guidance_interval_max=args.guidance_interval_max,
                timeshift=args.timeshift,
                precision=args.precision,
            )
            image_batches["ug"].append(decode_uint8(ug))
            del ug, noise_high
            if device.type == "cuda":
                torch.cuda.empty_cache()

    images = {
        variant: np.concatenate(batches, axis=0)
        for variant, batches in image_batches.items()
    }
    sample_names = [f"class{class_idx:03d}_seed{seed:010d}" for class_idx, seed in zip(resolved_classes, sample_seeds)]
    row_labels = [f"class {class_idx}, seed {seed}" for class_idx, seed in zip(resolved_classes, sample_seeds)]
    save_images(images, sample_names, outdir)
    figure_path = next_numbered_figure_path(outdir / args.figure)
    make_figure(images, row_labels, figure_path, trained_res=trained_res, high_res=high_res)
    print(f"Saved individual images under: {outdir}")
    print(f"Saved figure: {figure_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-name", default=DEFAULT_CKPT)
    parser.add_argument("--ckpt-path", default=None)
    parser.add_argument("--class-idx", default="281", help="ImageNet class index/list/range. Use -1 for random labels.")
    parser.add_argument("--seeds", default=None, help="Comma-separated seeds or ranges. Omit to randomize per row.")
    parser.add_argument("--random-seeds-per-class", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--guidance", type=float, default=3.2)
    parser.add_argument("--guidance-interval-min", type=float, default=0.1)
    parser.add_argument("--guidance-interval-max", type=float, default=1.0)
    parser.add_argument("--timeshift", type=float, default=1.0)
    parser.add_argument("--ug-scale", type=float, default=1.3)
    parser.add_argument("--ug-stop-frac", type=float, default=1.0)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--outdir", default="outputs/deco_ug")
    parser.add_argument("--figure", default="deco_ug_comparison.png")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
