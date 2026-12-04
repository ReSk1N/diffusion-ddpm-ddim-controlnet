import os
import argparse
from pathlib import Path

import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms
from PIL import Image
from p1_Unet import UNet
import random
import numpy as np
import torch.nn.functional as F

seed = 40  # pick any integer
#seed = 41
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ========================
# Diffusion functions
# ========================
def sigmoid_beta_schedule(timesteps, start=0.0001, end=0.02, k=6):
    steps = torch.linspace(-k, k, timesteps)
    sig = torch.sigmoid(steps)
    betas = start + sig * (end - start)
    return betas


def get_index_from_list(vals, t, x_shape):
    batch_size = t.shape[0]
    out = vals.gather(-1, t.cpu())
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1))).to(t.device)

@torch.no_grad()
def sample_digit(model, digit, num_images, T, cfg_scale, domain, device='cuda'):
    model.eval()
    img = torch.randn((num_images, 3, 28, 28), device=device)

    # conditional class labels
    y_cond = torch.full((num_images,), digit, device=device, dtype=torch.long)

    # conditional domain tensor (0 = MNIST-like, 1 = SVHN-like)
    domain_tensor = torch.full((num_images,), domain, device=device, dtype=torch.long)

    for i in reversed(range(T)):
        t = torch.full((num_images,), i, device=device, dtype=torch.long)

        # model prediction for (y=digit, domain)
        eps_cond = model(img, t, y=y_cond, domain=domain_tensor)

        # unconditional prediction (y=-1, same domain)
        eps_uncond = model(img, t, y=torch.full_like(y_cond, -1), domain=domain_tensor)

        # classifier-free guidance
        eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)

        # reverse diffusion step
        betas_t = get_index_from_list(betas, t, img.shape)
        sqrt_one_minus_alphas_cumprod_t = get_index_from_list(
            sqrt_one_minus_alphas_cumprod, t, img.shape
        )
        sqrt_recip_alphas_t = get_index_from_list(sqrt_recip_alphas, t, img.shape)

        model_mean = sqrt_recip_alphas_t * (img - betas_t * eps / sqrt_one_minus_alphas_cumprod_t)
        if i == 0:
            img = model_mean
        else:
            posterior_var_t = get_index_from_list(posterior_variance, t, img.shape)
            noise = torch.randn_like(img)
            img = model_mean + torch.sqrt(posterior_var_t) * noise

    # rescale to [0,1]
    resize = transforms.Resize((28, 28))
    img_resized = torch.clamp(img, -1, 1)
    img_resized = (img_resized + 1) / 2

    out_imgs = []
    for i in range(num_images):
        pil_img = transforms.ToPILImage()(resize(img_resized[i].cpu()))
        out_imgs.append(pil_img)
    return out_imgs


# ========================
# Main function
# ========================
def main(args):
    global betas, sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod, sqrt_recip_alphas, posterior_variance

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    T = 1000

    # Load model with domain support
    model = UNet(img_ch=3, num_classes=11, base_ch=128, tdim=256, use_domain=True).to(device)
    checkpoint_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "p1_model.pth")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state'])
    
    # Diffusion schedules
    betas = sigmoid_beta_schedule(T)
    alphas = 1. - betas
    alphas_cumprod = torch.cumprod(alphas, axis=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
    posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

    # Output folders
    output_root = os.path.join(args.out_dir)
    mnistm_root = os.path.join(output_root, "mnistm")
    svhn_root = os.path.join(output_root, "svhn")
    os.makedirs(mnistm_root, exist_ok=True)
    os.makedirs(svhn_root, exist_ok=True)

    num_images = 50
    print("Ready for Generation!")
    
    # Generate digits for both domains
    for digit in range(10):
        if digit % 2 == 0:
            domain = 0  # MNISTM-like
            save_root = mnistm_root
        else:
            domain = 1  # SVHN-like
            save_root = svhn_root

        out_imgs = sample_digit(model, digit, num_images, T=T, cfg_scale=4.0, domain=domain, device=device)
        for idx, img in enumerate(out_imgs):
            save_path = os.path.join(save_root, f"{digit}_{idx+1:03d}.png")
            img.save(save_path)
            print(f"Saved {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out_dir", type=str, help="Output directory")
    args = parser.parse_args()
    main(args)
