import os
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from torchvision import transforms
from PIL import Image
import numpy as np
from UNet import UNet
from utils import beta_scheduler

def load_noise_files(noise_dir, device):
    """Load 00.pt..09.pt into a stacked tensor [B, C, H, W]."""
    tensors = []
    for i in range(10):
        fname = os.path.join(noise_dir, f"{i:02d}.pt")
        if not os.path.exists(fname):
            raise FileNotFoundError(f"Expected noise file not found: {fname}")
        t = torch.load(fname, map_location=device)
        # If the saved tensor has no batch dim, ensure shape is [C,H,W]
        if t.dim() == 3:
            t = t.unsqueeze(0)  # make batch dim
        # We'll stack later; ensure each is single-sample batch
        if t.size(0) != 1:
            # If user saved a multi-sample tensor, take the first
            t = t[:1]
        tensors.append(t.squeeze(0))
    return torch.stack(tensors, dim=0)  # [10, C, H, W]


def load_ground_truths(noise_dir, device):
    """Load ground-truth PNG images 00.png..09.png and return tensor [10, C, H, W] in [0,1]."""
    imgs = []
    to_tensor = transforms.ToTensor()  # HWC->CHW range [0,1]
    for i in range(10):
        p = os.path.join(noise_dir, f"{i:02d}.png")
        if not os.path.exists(p):
            raise FileNotFoundError(f"Expected ground-truth PNG not found: {p}")
        pil = Image.open(p).convert("RGB")
        img_t = to_tensor(pil).to(device)  # [C,H,W] in [0,1]
        imgs.append(img_t)
    return torch.stack(imgs, dim=0)  # [10, C, H, W]


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)

    # --- load model ---
    # User must ensure UNet import resolves to their UNet class
    model = UNet().to(device)
    ckpt = torch.load(args.model_path, map_location=device)
    # ckpt may be state_dict or wrapped; handle common shapes
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt
    # If keys are prefixed (module.), attempt to fix
    try:
        model.load_state_dict(state)
    except RuntimeError:
        # try stripping 'module.' prefix
        new_state = {}
        for k, v in state.items():
            nk = k.replace("module.", "") if k.startswith("module.") else k
            new_state[nk] = v
        model.load_state_dict(new_state)
    model.eval()

    # --- load noises and ground truths ---
    noises = load_noise_files(args.noise_dir, device)  # [10, C, H, W]
    #gt = load_ground_truths("/kaggle/input/p2-data/face/GT", device)    # [10, C, H, W]

    b, c, h, w = noises.shape

    # --- build betas / alphas ---
    # beta_scheduler returns an array of length 1000 (dtype float64 in provided utils)
    betas = beta_scheduler(n_timestep=1000).to(device).to(torch.float32)  # [1000]
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)  # alpha_bar[t_idx] corresponds to t = t_idx+1

    # --- uniform timestep scheduler (50 steps): 981, 961, ..., 21, 1 ---
    timesteps = list(range(981, 0, -20))  # [981, 961, ..., 1] length 50
    assert len(timesteps) == 50

    eta = 0.0  # deterministic DDIM

    # Prepare initial x_t at t_start=981 -> this script assumes provided noises correspond to t=981
    x_t = noises.to(device)  # [10, C, H, W]

    sqrt = torch.sqrt
    eps = torch.randn  # not used because eta=0

    with torch.no_grad():
        # Iterate transitions from t -> t_prev for all pairs in timesteps except last
        for k in range(len(timesteps) - 1):
            t = timesteps[k]         # current timestep (1-based)
            t_prev = timesteps[k+1]  # next timestep down (1-based)

            # index into alphas_cumprod: array index = t-1
            alpha_bar_t = alphas_cumprod[t - 1].to(device)        # scalar
            alpha_bar_tprev = alphas_cumprod[t_prev - 1].to(device)  # scalar

            # make batchwise tensors
            alpha_bar_t_b = alpha_bar_t.view(1, 1, 1, 1).expand(b, -1, -1, -1)
            alpha_bar_tprev_b = alpha_bar_tprev.view(1, 1, 1, 1).expand(b, -1, -1, -1)

            # predict eps_theta(x_t, t)
            t_tensor = torch.full((b,), t, dtype=torch.long, device=device)  # model expects 1-based t per your example
            eps_theta = model(x_t, t_tensor)  # expected shape [B, C, H, W]

            # predict x0
            coef1 = sqrt(1.0 - alpha_bar_t_b)
            x0_pred = (x_t - coef1 * eps_theta) / sqrt(alpha_bar_t_b)

            # e_dir
            e_dir = (x_t - sqrt(alpha_bar_t_b) * x0_pred) / coef1

            # sigma_t (DDIM)
            # sigma = eta * sqrt((1-alpha_bar_tprev)/(1-alpha_bar_t)) * sqrt(1 - alpha_bar_t/alpha_bar_tprev)
            # These are scalars but compute in tensor form for safety
            one_minus_ab_t = (1.0 - alpha_bar_t).clamp(min=1e-12)
            one_minus_ab_tprev = (1.0 - alpha_bar_tprev).clamp(min=1e-12)
            frac = (one_minus_ab_tprev / one_minus_ab_t).clamp(min=0.0)
            inner = (1.0 - (alpha_bar_t / alpha_bar_tprev)).clamp(min=0.0)

            sigma_t = eta * torch.sqrt(frac * inner).to(device)  # scalar tensor

            # coefficients
            coef_x0 = sqrt(alpha_bar_tprev_b)
            coef_dir = torch.sqrt((1.0 - alpha_bar_tprev_b - sigma_t**2).clamp(min=0.0))

            # because eta = 0, sigma_t == 0, so no noise term
            x_t = coef_x0 * x0_pred + coef_dir * e_dir
            # loop continues

        # After transitions down to last timestep (which is 1), compute final x0 from x_1:
        t_final = timesteps[-1]  # should be 1
        t_final_tensor = torch.full((b,), t_final, dtype=torch.long, device=device)
        eps_theta = model(x_t, t_final_tensor)
        alpha_bar_t = alphas_cumprod[t_final - 1].to(device)
        alpha_bar_t_b = alpha_bar_t.view(1,1,1,1).expand(b,-1,-1,-1)
        x0_hat = (x_t - torch.sqrt(1.0 - alpha_bar_t_b) * eps_theta) / torch.sqrt(alpha_bar_t_b)  # [B,C,H,W]

    # --- normalization: convert x0_hat to [0,1] for saving and MSE comparison ---
    # Heuristic: if x0_hat has values mostly in [-1,1], map (x+1)/2; otherwise assume already [0,1].

    x0_scaled_list = []
    for i in range(x0_hat.size(0)):
        img = x0_hat[i]            # [C,H,W]
        min_val = img.min()
        max_val = img.max()
        x0_scaled = (img - min_val) / (max_val - min_val)  # add small eps to avoid div0
        x0_scaled_list.append(x0_scaled)

    x0_for_save = torch.stack(x0_scaled_list, dim=0) 

    '''# compute per-image MSE against ground truth (which we loaded into gt earlier)
    # ensure gt on same device and shape [B,C,H,W]
    gt_tensor = gt.to(device)
    # If ground-truth has different spatial dims, resize prediction to match
    if gt_tensor.shape[2:] != x0_for_save.shape[2:]:
        # resize prediction to GT size using bilinear (shouldn't happen often)
        x0_for_save_resized = F.interpolate(x0_for_save, size=gt_tensor.shape[2:], mode='bilinear', align_corners=False)
    else:
        x0_for_save_resized = x0_for_save'''

    x0_for_save_resized = x0_for_save
    
    mses = []

    min_val_after = float(x0_for_save_resized.min().cpu().item())
    max_val_after = float(x0_for_save_resized.max().cpu().item())
    print(f"Predicted x0 range after scaling: min={min_val_after:.6f}, max={max_val_after:.6f}")

    for i in range(b):
        pred = x0_for_save_resized[i]
        #target = gt_tensor[i]
        
        # Convert to [0,255] float for MSE computation
        #pred_255 = (pred * 255.0).clamp(0, 255)
        #target_255 = (target * 255.0).clamp(0, 255)

        #mse = F.mse_loss(pred_255, target_255).item()
        #mses.append(mse)

        # save image as 2-digit filename
        out_path = os.path.join(args.out_dir, f"{i:02d}.png")
        save_image(pred, out_path)
        print(f"Saved {out_path} ")

    #mean_mse = float(np.mean(mses))
    #print(f"Mean MSE over {b} images: {mean_mse:.8e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("noise_dir", type=str, help="Directory containing input noises 00.pt..09.pt and ground-truth PNGs 00.png..09.png")
    parser.add_argument("out_dir", type=str, help="Directory to write generated images")
    parser.add_argument("model_path", type=str, help="Path to pretrained UNet weights (.pt)")
    args = parser.parse_args()
    main(args)
