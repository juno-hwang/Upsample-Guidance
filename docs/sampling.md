# Pixel-space sampling

Start with a 2× spatial scale, θ = 1.3 and η = 1. θ weights the correction to the block mean of the predicted noise. η is the fraction of initial denoising steps on which UG is active. Block averaging and nearest-neighbor replication act directly on RGB intensities. The coarse prediction can therefore guide the full pixel-space trajectory in the tested models.

| Model | Training → sampling | Setting used in the paper |
|---|---|---|
| CelebA-HQ DDPM | 256² → 512² | Deterministic DDIM, 25 steps. The 30k FID sweep tested θ = 0, 0.8, 0.9, 1, 1.1, 1.2, 1.3, 1.5 and 2. The best region was around 1.3. The human study used 1.35. |
| CIFAR-10 DDPM | 32² → 64² | DDPM, 1,000 steps, θ = 1.3. Qualitative experiment. |
| ImageNet EDM2 | 64² → 128² | Pixel-space img64 model, Heun solver, θ = 1.3. The historical figure's step count was unrecorded. |
| ImageNet DeCo-XL/16 | 256² → 512² | 30 Euler steps, bf16, timeshift 1, CFG 3.2 on (0.1, 1]. The lowest FID occurred at θ = 1.2 for epoch 320 and 1.3 for epoch 800. |
| Text-to-image DeCo-XXL/16 | 512² → 1024² | Flow ODE, θ = 1.3. Qualitative experiment. Its step count and CFG were unrecorded. |

The CelebA-HQ example uses the [variance-preserving update](../guidance.py). The auxiliary network sees a normalized block average at the timestep with the nearest matched log-SNR. Its noise prediction is divided by the spatial scale before updating the coarse component. The [EDM2 sampler](../examples/edm2_ug_sample.py) applies UG to the noise derivative of the denoised image. The [DeCo sampler](../examples/deco_ug_sample.py) converts the flow time, input amplitude and low-resolution velocity.

## ImageNet examples

Run from the repository root. Install the upstream dependencies for the example you use and `matplotlib` for its comparison figure. These commands use the upstream source revisions checked against the corresponding archived model or sampler code.

```bash
git clone https://github.com/Zehong-Ma/DeCo.git examples/DeCo
git -C examples/DeCo checkout 0792af05c9d8dce6c61e5636d136488f264065c7
python examples/deco_ug_sample.py --class-idx 281 --seeds 0 --steps 30 --ug-scale 1.3
```

```bash
git clone https://github.com/NVlabs/edm2.git examples/edm2
git -C examples/edm2 checkout 4bf8162f601bcc09472ce8a32dd0cbe8889dc8fc
python examples/edm2_ug_sample.py --preset edm2-img64-s-fid --class-idx 281 --seeds 0 --steps 32 --ug-scale 1.3
```

The EDM2 command uses 32 steps for this example. For CelebA-HQ FID use 30,000 images at each strength and the same initial noise across strengths. Compare 512² outputs against the 512² reference, including the Lanczos baseline obtained from coupled native samples. The native 256² reference is evaluated at its own resolution. The original CelebA-HQ run did not preserve a replayable list of initial noise seeds.

## DeCo FID (Fig. 11)

Generate 50 samples for each of 1,000 ImageNet classes, with seeds 0 through 49,999. The epoch-320 and epoch-800 sweeps each use seven strengths from 0.9 to 1.5. The native 512² reference model is the epoch-340 checkpoint. The following commands cover the epoch-320 sweep and baselines. For the epoch-800 sweep, use `--ckpt-256-epoch 800` and separate output directories. Both sweeps used batch size 8 for UG and Lanczos. The native 512² run used batch size 8 for `native320` and batch size 2 for `native800`.

```bash
python examples/deco_fid_sample.py --ckpt-256-epoch 320 --samples-per-class 50 --batch-size 8 --no-native512 --outdir outputs/epoch320
python examples/deco_fid_sample.py --ckpt-256-epoch 320 --samples-per-class 50 --batch-size 8 --no-ug --no-lanczos --outdir outputs/native320
python examples/edm2/calculate_metrics.py calc --metrics=fid --images=examples/outputs/epoch320/ug_scale_1p20 --ref=https://nvlabs-fi-cdn.nvidia.com/edm2/dataset-refs/img512.pkl
```

The same 512² FID reference is used for the UG, Lanczos and native rows. [All 18 FID results](../results/deco_fid.csv) · [Checkpoint revisions and reference checksum](../configs/assets.json)
