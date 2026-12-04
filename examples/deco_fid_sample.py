"""Generate DeCo ImageNet samples for the 512x512 FID experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import PIL.Image
import torch
from tqdm import tqdm

from deco_ug_sample import (
    ROOT,
    decode_uint8,
    downsample,
    download_checkpoint,
    load_deco_model,
    make_labels,
    make_noise,
    sample_deco,
)


DEFAULT_CKPT_256 = "imagenet256_epoch800.ckpt"
CKPT_256_EPOCH320 = "imagenet256_epoch320.ckpt"
DEFAULT_CKPT_512 = "imagenet512_epoch340.ckpt"


def parse_float_list(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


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


def scale_tag(value: float) -> str:
    return f"{value:.2f}".replace(".", "p")


def cast_noise(noise: torch.Tensor, precision: str) -> torch.Tensor:
    if precision == "bf16":
        return noise.to(torch.bfloat16)
    if precision == "fp16":
        return noise.to(torch.float16)
    return noise


def resolve_ckpt(path: str | None, name: str) -> Path:
    if path:
        return Path(path).expanduser()
    return download_checkpoint(name, ROOT / "cache" / "huggingface" / "deco")


def make_specs(classes: list[int], samples_per_class: int, seed_base: int) -> list[tuple[int, int, int]]:
    specs: list[tuple[int, int, int]] = []
    sample_idx = 0
    for repeat_idx in range(samples_per_class):
        for class_idx in classes:
            specs.append((sample_idx, class_idx, seed_base + sample_idx))
            sample_idx += 1
    return specs


def sample_name(sample_idx: int, class_idx: int, seed: int) -> str:
    return f"sample{sample_idx:06d}_class{class_idx:03d}_seed{seed:010d}.png"


def save_manifest(specs: list[tuple[int, int, int]], outdir: Path, args: argparse.Namespace) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    with (outdir / "sampling_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
    with (outdir / "sampling_manifest.jsonl").open("w", encoding="utf-8") as f:
        for sample_idx, class_idx, seed in specs:
            row = {"sample_idx": sample_idx, "class_idx": class_idx, "seed": seed, "filename": sample_name(sample_idx, class_idx, seed)}
            f.write(json.dumps(row, sort_keys=True) + "\n")


def save_uint8_batch(images: np.ndarray, batch_specs: list[tuple[int, int, int]], outdir: Path, skip_existing: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for image, (sample_idx, class_idx, seed) in zip(images, batch_specs):
        path = outdir / sample_name(sample_idx, class_idx, seed)
        if skip_existing and path.exists():
            continue
        PIL.Image.fromarray(image, "RGB").save(path)


def save_lanczos_batch(images: np.ndarray, batch_specs: list[tuple[int, int, int]], outdir: Path, size: int, skip_existing: bool) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for image, (sample_idx, class_idx, seed) in zip(images, batch_specs):
        path = outdir / sample_name(sample_idx, class_idx, seed)
        if skip_existing and path.exists():
            continue
        image_pil = PIL.Image.fromarray(image, "RGB").resize((size, size), PIL.Image.Resampling.LANCZOS)
        image_pil.save(path)


def sample_with_256_model(
    specs: list[tuple[int, int, int]],
    args: argparse.Namespace,
    outdir: Path,
    device: torch.device,
) -> None:
    ckpt_path = resolve_ckpt(args.ckpt_256_path, args.ckpt_256_name)
    model = load_deco_model(ckpt_path, device=device, precision=args.precision)
    print(f"Loaded 256 checkpoint: {ckpt_path}")

    ug_dirs = [(scale, outdir / f"ug_scale_{scale_tag(scale)}") for scale in parse_float_list(args.ug_scales)] if args.do_ug else []
    lanczos_dir = outdir / "lanczos512"
    batch_size = max(1, args.batch_size)

    total_batches = (len(specs) + batch_size - 1) // batch_size
    with torch.inference_mode():
        pbar = tqdm(range(0, len(specs), batch_size), desc="256-model", unit="batch", total=total_batches)
        for start in pbar:
            end = min(start + batch_size, len(specs))
            batch_specs = specs[start:end]
            seeds = [seed for _sample_idx, _class_idx, seed in batch_specs]
            classes = [class_idx for _sample_idx, class_idx, _seed in batch_specs]
            cond, uncond, _ = make_labels(classes, seeds, device=device)
            noise_high = cast_noise(make_noise(seeds, (3, args.output_resolution, args.output_resolution), device=device), args.precision)

            if args.do_lanczos:
                noise_256 = downsample(noise_high, args.scale) * args.scale
                native_256 = sample_deco(
                    model, noise_256, cond, uncond, scale=1, ug_scale=0.0, ug_stop_frac=args.ug_stop_frac,
                    num_steps=args.steps, guidance=args.guidance, guidance_interval_min=args.guidance_interval_min,
                    guidance_interval_max=args.guidance_interval_max, timeshift=args.timeshift, precision=args.precision,
                )
                save_lanczos_batch(decode_uint8(native_256), batch_specs, lanczos_dir, args.output_resolution, args.skip_existing)
                del native_256, noise_256

            for ug_scale, ug_dir in ug_dirs:
                ug = sample_deco(
                    model, noise_high, cond, uncond, scale=args.scale, ug_scale=ug_scale, ug_stop_frac=args.ug_stop_frac,
                    num_steps=args.steps, guidance=args.guidance, guidance_interval_min=args.guidance_interval_min,
                    guidance_interval_max=args.guidance_interval_max, timeshift=args.timeshift, precision=args.precision,
                )
                save_uint8_batch(decode_uint8(ug), batch_specs, ug_dir, args.skip_existing)
                del ug
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            del noise_high
            if device.type == "cuda":
                torch.cuda.empty_cache()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def sample_with_512_model(
    specs: list[tuple[int, int, int]],
    args: argparse.Namespace,
    outdir: Path,
    device: torch.device,
) -> None:
    ckpt_path = resolve_ckpt(args.ckpt_512_path, args.ckpt_512_name)
    model = load_deco_model(ckpt_path, device=device, precision=args.precision)
    print(f"Loaded 512 checkpoint: {ckpt_path}")

    native_dir = outdir / "native512"
    batch_size = max(1, args.batch_size)
    total_batches = (len(specs) + batch_size - 1) // batch_size
    with torch.inference_mode():
        pbar = tqdm(range(0, len(specs), batch_size), desc="512-model", unit="batch", total=total_batches)
        for start in pbar:
            end = min(start + batch_size, len(specs))
            batch_specs = specs[start:end]
            seeds = [seed for _sample_idx, _class_idx, seed in batch_specs]
            classes = [class_idx for _sample_idx, class_idx, _seed in batch_specs]
            cond, uncond, _ = make_labels(classes, seeds, device=device)
            noise = cast_noise(make_noise(seeds, (3, args.output_resolution, args.output_resolution), device=device), args.precision)
            images = sample_deco(
                model, noise, cond, uncond, scale=1, ug_scale=0.0, ug_stop_frac=args.ug_stop_frac,
                num_steps=args.steps, guidance=args.guidance, guidance_interval_min=args.guidance_interval_min,
                guidance_interval_max=args.guidance_interval_max, timeshift=args.timeshift, precision=args.precision,
            )
            save_uint8_batch(decode_uint8(images), batch_specs, native_dir, args.skip_existing)
            del images, noise
            if device.type == "cuda":
                torch.cuda.empty_cache()

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = ROOT / outdir

    classes = parse_int_list(args.class_idx)
    specs = make_specs(classes, args.samples_per_class, args.seed_base)
    save_manifest(specs, outdir, args)

    print(f"Output: {outdir}")
    print(f"Samples: {len(specs)} ({len(classes)} classes x {args.samples_per_class})")
    if args.do_ug or args.do_lanczos:
        sample_with_256_model(specs, args, outdir, device)
    if args.do_native512:
        sample_with_512_model(specs, args, outdir, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="outputs/deco_fid_samples")
    parser.add_argument("--class-idx", default="0-999")
    parser.add_argument("--samples-per-class", type=int, default=1)
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--ug-scales", default="0.9,1.0,1.1,1.2,1.3,1.4,1.5")
    parser.add_argument("--ckpt-256-name", default=DEFAULT_CKPT_256, help=f"HuggingFace file name under zehongma/DeCo (default {DEFAULT_CKPT_256}).")
    parser.add_argument(
        "--ckpt-256-epoch",
        type=int,
        choices=[320, 800],
        default=None,
        help=f"Shortcut for ImageNet256 DeCo-XL ckpt: imagenet256_epoch<EPOCH>.ckpt (e.g. 320 -> {CKPT_256_EPOCH320}). Mutually exclusive with --ckpt-256-path.",
    )
    parser.add_argument("--ckpt-512-name", default=DEFAULT_CKPT_512)
    parser.add_argument("--ckpt-256-path", default=None)
    parser.add_argument("--ckpt-512-path", default=None)
    parser.add_argument("--output-resolution", type=int, default=512)
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=3.2)
    parser.add_argument("--guidance-interval-min", type=float, default=0.1)
    parser.add_argument("--guidance-interval-max", type=float, default=1.0)
    parser.add_argument("--timeshift", type=float, default=1.0)
    parser.add_argument("--ug-stop-frac", type=float, default=1.0)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-ug", dest="do_ug", action="store_false")
    parser.add_argument("--no-lanczos", dest="do_lanczos", action="store_false")
    parser.add_argument("--no-native512", dest="do_native512", action="store_false")
    parser.set_defaults(do_ug=True, do_lanczos=True, do_native512=True)
    args = parser.parse_args()
    if args.ckpt_256_path and args.ckpt_256_epoch is not None:
        parser.error("--ckpt-256-path and --ckpt-256-epoch are mutually exclusive")
    if args.ckpt_256_epoch is not None:
        args.ckpt_256_name = f"imagenet256_epoch{args.ckpt_256_epoch}.ckpt"
    run(args)


if __name__ == "__main__":
    main()
