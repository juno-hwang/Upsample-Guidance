# Reproducing the paper

For pixel-space generation, start with the [CelebA-HQ and ImageNet recipes](sampling.md). The [asset manifest](../configs/assets.json) records the checkpoint identifiers, revisions and available SHA-256 checksums. The [metric configuration](../configs/metrics.json) identifies the CLIP encoder and aesthetic predictor.

| Paper item | Released inputs and results |
|---|---|
| Fig. 11, ImageNet pixel-space FID | [Sampler and scoring commands](sampling.md#deco-fid-fig-11), [all 18 scores](../results/deco_fid.csv) |
| Tables 1 and A5, human preference | [Aggregate votes](../results/human_preference.csv). Divide each count by its table total. The same 72 participants selected one method for each of 12 CelebA-HQ or 13 SD1.5 image sets. |
| Table 2, latency | [Seven sample IDs and seeds](../configs/runtime.json), [eight methods with time, memory and U-Net calls](../results/runtime.csv). Warm up once, then time six runs in one process on TITAN RTX with SD1.5 and Real-ESRGAN co-resident. Timing includes sampling, decoding and applicable upscaling. Prompt encoding and file I/O are outside the timed region. |
| Table 3, confirmation | [Fixed evaluation subset and settings](../configs/sd15_confirmation.json), [scores](../results/confirmation_scores.csv), [paired bootstrap intervals](../results/confirmation_differences.csv). Run `python reproduce/confirmation.py`. |
| Table 4, paired intervals | [SD1.5 scores](../results/sd15_scores.csv). For each metric, subtract each comparator (No-UG, default UG or HiDiffusion) from short-window UG after averaging seeds within each prompt. See the bootstrap procedure below. |
| Table A1, model settings | [Pixel settings](sampling.md), [latent settings](latent.md), [SDXL config](../configs/sdxl.json). CFG is inapplicable to unconditional models. Missing historical settings are identified as unrecorded. |
| Tables A2 and A7, SD1.5 comparison and native consistency | [Per-sample scores](../results/sd15_scores.csv), [settings and exact seeds](../configs/sd15_main.json). Run `python reproduce/table_scores.py` to print the means and standard deviations for both tables. |
| Table A3, block averaging | [Selected filenames](../configs/snr_inputs.json), [preprocessing, noise seed and results](../results/snr.json). RGB values are in [−1, 1]. Signal retention is the fraction of uncentered mean-square intensity retained after pooling. |
| Table A4, aspect ratio and scale | [Dimensions, seeds and settings](../configs/sd15_geometry.json), [per-sample scores](../results/geometry_scores.csv). Width and height identify the landscape and portrait cases. |
| Table A6, schedule tuning | [Twelve settings and seeds](../configs/sd15_tuning.json), [individual scores](../results/tuning_scores.csv), [prompt-level means](../results/tuning.csv). |
| Table A8, qualitative audit | [The eight prespecified IDs and observations](../results/qualitative.json). The suffix `_s0` identifies the first archived seed for each prompt. |

## Prompt and metric protocol

The prompts come from [DPG-Bench in the DeCo release](https://github.com/Zehong-Ma/DeCo/tree/0792af05c9d8dce6c61e5636d136488f264065c7/evaluations/dpg/prompts). The [DPG-Bench split](../configs/dpg_split.json) contains the exact prompt text, source filename, hash and order. With split seed 20261006, 64 prompts were used for tuning, 1,000 for evaluation and one was unused. Confirmation used evaluation indices 768 through 831. Each sampling config lists the actual integer generation seed per sample. SD1.5 generation uses batch size 1, empty negative prompts and CPU float32 initial noise cast to fp16. The native input is the normalized block average of the high-resolution noise.

SD1.5 uses 30 deterministic DDIM steps and CFG 7.5. HiRes-style uses 20 native steps, RGB Lanczos resizing and 10 img2img refinement steps at strength 0.5 (refinement RNG seed = generation seed + 10,000,000). MultiDiffusion uses four views per batch with circular padding disabled. HiDiffusion uses the pinned implementation in the asset manifest. Native + Real-ESRGAN applies the x2plus weights to the native output, batch size 1. SDXL uses 25 steps, CFG 5, batch size 1 and VAE tiling.

Average both seeds within each prompt before computing means, standard deviations or paired differences. The geometry experiment uses one seed. Tables A2 and A7 use the sample standard deviation across prompts for every method. Tables 3 and 4 use the 2.5th and 97.5th percentiles of 2,000 bootstrap means of paired prompt differences (64 and 1,000 prompts, respectively). For Table 4, sort by prompt ID, initialize NumPy’s default_rng with seed 20261006 for each comparison and draw 1,000 prompt indices with replacement per replicate. CLIP uses 77-token truncation. For SSIM, convert each RGB channel to [0, 1] after Lanczos downsampling to native size. Use a Gaussian window (σ = 1.5, truncate = 3.5), reflective padding, population covariance and a five-pixel border crop. The image–image CLIP distance is one minus the cosine between separately preprocessed image embeddings.

## Which SD1.5 images were scored?

On 7 October 2026 we generated and scored the 64-prompt confirmation set (Table 3, `confirmation_scores.csv`) using Diffusers 0.36.0 and PyTorch 2.1.2. On 2 December 2026 we generated and scored short-window UG (`ug_selected`) and HiDiffusion for the full 1,000-prompt benchmark (Tables 4, A2 and A7, `sd15_scores.csv`) using Diffusers 0.37.0.dev0 and PyTorch 2.10.0. The full benchmark retained the October scores for the six other settings. Both runs used SD1.5 revision `451f4fe` and the same pinned CLIP model.

For the 128 overlapping short-window UG samples, the prompts and seeds match across runs, but the generated PNGs differ. For example, `evaluation_0792_s0` (seed 202611644) scored 0.3054 in October and 0.3336 in December. Each value comes from scoring the image generated in that run. Use the corresponding CSV for each table.

## Software

The October SD1.5 benchmark used two environments. Of the 2,000 prompt–seed pairs, 1,550 ran with PyTorch 2.1.2+cu121 and Diffusers 0.36.0, and 450 with PyTorch 2.10.0+cu130 and Diffusers 0.37.0.dev0. Each pair shared its environment across the five original diffusion settings. Real-ESRGAN used the saved native images. SDXL and the December SD1.5 runs used the latter diffusion environment. The October metric runs used Python 3.8.17, Transformers 4.46.3, SciPy 1.10.1 and Pillow 9.3.0. The December evaluation used Python 3.12 and Transformers 4.57.3. The root requirements are for the CelebA-HQ example. Model weights and upstream libraries retain their respective licenses.

## Fig. 4 hierarchical ablation

This motivating experiment trained two pixel-space EfficientUNets on CelebA. Both used 1,000 diffusion timesteps, four downsampling stages, middle depth two, two residual blocks per stage and an initial 3×3 convolution of width 128. The 32² full-noise predictor used base width 512, noise MSE, micro-batch 64 with two accumulation steps and 214,000 EMA updates. The 64² residual predictor used base width 256, a target of ε − U[D[ε]], micro-batch 32 with two accumulation steps and 167,000 EMA updates.

Both checkpoints recorded learning rate 0.0001, Adam-family β = (0.9, 0.999), ε = 1e−8, weight decay 0.01, AMSGrad disabled and EMA decay 0.9999. Sampling used deterministic DDIM with 500 steps, block averaging, nearest-neighbor upsampling and clipping to [−1, 1]. The β and learning-rate schedule histories, exact optimizer class, training split, preprocessing, seed and per-panel flags were unrecorded.
