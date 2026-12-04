# Diffusion Models: Conditional DDPM, Deterministic DDIM & ControlNet

PyTorch implementations exploring three pillars of modern diffusion-based generative modeling:
1. **Multi-Domain Conditional DDPM (`p1_code/`)**: From-scratch U-Net diffusion model with Classifier-Free Guidance (CFG) for conditional digit synthesis across MNIST-M and SVHN domains.
2. **Deterministic DDIM Sampling (`p2_code/`)**: Accelerated deterministic ODE sampling and latent interpolation from Gaussian noise tensors.
3. **ControlNet Guided Generation (`stable-diffusion/`)**: Spatial condition control (ControlNet) built on top of Stable Diffusion v1.4 with DDIM sampling.

## Method Overview

### 1. Conditional DDPM with Classifier-Free Guidance (`p1_code/`)
- Implements a custom U-Net (`p1_Unet.py`) conditioned jointly on digit class (`0–9`) and visual domain (`0 = MNIST-M`, `1 = SVHN`).
- Uses a sigmoid beta schedule (`beta_start = 1e-4`, `beta_end = 0.02`, `k = 6`) and classifier-free guidance (`eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)`) during reverse diffusion sampling.

### 2. Deterministic DDIM Sampler (`p2_code/`)
- Implements accelerated non-Markovian DDIM reverse sampling from saved initial noise tensors (`00.pt`–`09.pt`) using configurable stochasticity (`eta`) and step schedules (`UNet.py`, `utils.py`, `p2_sampling.py`).

### 3. ControlNet on Stable Diffusion v1.4 (`stable-diffusion/`)
- Conditions Stable Diffusion v1.4 via ControlNet (`cldm`) and `DDIMSampler` (`stable-diffusion/p3_sampling.py`) for prompt- and structure-guided image generation.

## Quickstart

```bash
# Base dependencies
pip install -r requirements.txt

# Optional: Conda environment for Stable Diffusion / ControlNet
cd stable-diffusion
conda env create -f environment.yaml
conda activate ldm
pip install -e .
```

### Download Checkpoints
```bash
bash hw2_download_ckpt.sh
```
For ControlNet inference, place `sd-v1-4.ckpt` under `stable-diffusion/models/ldm/stable-diffusion-v1/model.ckpt`.

### Run Sampling
```bash
# Task 1: Conditional DDPM (MNIST-M + SVHN)
bash hw2_1.sh <output_dir>

# Task 2: Deterministic DDIM
bash hw2_2.sh <noise_dir> <output_dir> <pretrained_unet_ckpt>

# Task 3: ControlNet + Stable Diffusion v1.4
bash hw2_3.sh <prompt_json> <source_img_dir> <output_dir> <sd_ckpt_path>
```

## Project Structure

```text
├── p1_code/
│   ├── p1_Unet.py           # Class- and domain-conditioned U-Net
│   ├── p1_dataset.py        # Combined MNIST-M / SVHN dataset loader
│   ├── p1_train.py          # DDPM training loop
│   └── p1_sampling.py       # CFG reverse diffusion sampler
├── p2_code/
│   ├── UNet.py              # Pretrained UNet architecture
│   ├── utils.py             # Beta scheduler utilities
│   └── p2_sampling.py       # Deterministic DDIM sampler
├── stable-diffusion/        # LDM & ControlNet modules + p3_sampling.py
├── hw2_1.sh / hw2_2.sh / hw2_3.sh
├── hw2_download_ckpt.sh
└── requirements.txt
```
