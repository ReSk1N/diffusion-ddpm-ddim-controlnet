import os
import random
import torch
import numpy as np
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader

from p1_dataset import DigitsDataset, transform
from p1_Unet import UNet

# ========================
# Scheduler:  beta schedule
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

def forward_diffusion_sample(x_0, t, device="cpu"):
    noise = torch.randn_like(x_0)
    sqrt_alphas_cumprod_t = get_index_from_list(sqrt_alphas_cumprod, t, x_0.shape)
    sqrt_one_minus_alphas_cumprod_t = get_index_from_list(
        sqrt_one_minus_alphas_cumprod, t, x_0.shape
    )
    return (
        sqrt_alphas_cumprod_t.to(device) * x_0.to(device) +
        sqrt_one_minus_alphas_cumprod_t.to(device) * noise.to(device),
        noise.to(device)
    )

# ========================
# Config
# ========================
T = 1000
BATCH_SIZE = 64
IMG_SIZE = 28
EPOCHS = 50
SAVE_DIR = "/content/drive/MyDrive/DLCV_HW2/checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# ========================
# Diffusion terms
# ========================
betas = sigmoid_beta_schedule(T)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, axis=0)
alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod)
posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

# ========================
# Loss function
# ========================
def get_loss(model, x_0, t, y=None, domain=None):
    x_noisy, noise = forward_diffusion_sample(x_0, t, device)
    noise_pred = model(x_noisy, t, y=y, domain=domain)
    return ((noise-noise_pred)**2).mean()

# ========================
# Checkpoint utilities
# ========================
def save_checkpoint(model, optimizer, epoch, best_loss, path):
    state = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'best_loss': best_loss
    }
    torch.save(state, path)

def save_latest_checkpoint(model, optimizer, epoch, best_loss, path):
    state = {
        'epoch': epoch,
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'best_loss': best_loss
    }
    torch.save(state, path)

def load_checkpoint(model, optimizer, path, device):
    if os.path.exists(path):
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
        optimizer.load_state_dict(checkpoint['optimizer_state'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        print(f"✅ Loaded checkpoint from {path}, resuming at epoch {start_epoch}")
        return start_epoch, best_loss
    else:
        print("No checkpoint found, starting from scratch")
        return 0, float("inf")

# ========================
# Main
# ========================
if __name__ == "__main__":
    # Check predicted noise mean per channel at random t
    mnistm_path = r"/content/hw2_p1/mnistm/data"
    svhn_path = r"/content/hw2_p1/svhn/data"
    mnistm_csv = os.path.join(os.path.dirname(mnistm_path), "train.csv")
    svhn_csv = os.path.join(os.path.dirname(svhn_path), "train.csv")

    dataset = DigitsDataset(mnistm_path, svhn_path, mnistm_csv, svhn_csv, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = UNet(img_ch=3, base_ch=128, tdim=256, num_classes=11, use_domain=True).to(device)
    optimizer = Adam(model.parameters(), lr=5e-4)
    print("Num params: ", sum(p.numel() for p in model.parameters()))

    checkpoint_path = os.path.join(SAVE_DIR, "checkpoint.pth")
    #start_epoch, best_loss = load_checkpoint(model, optimizer, checkpoint_path, device)
    start_epoch, best_loss = load_checkpoint(model, optimizer, "/content/drive/MyDrive/DLCV_HW2/checkpoints/checkpoint50.pth", device)
    #model.load_state_dict(torch.load("/content/drive/MyDrive/DLCV_HW2/checkpoints/checkpoint750.pth", map_location=device)['model_state'])

    p_drop = 0.15  # classifier-free guidance probability

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(dataloader):
            optimizer.zero_grad()
            imgs, labels, domains = batch    # <--- make sure dataloader returns domains
            imgs, labels, domains = imgs.to(device), labels.to(device), domains.to(device)

            # Classifier-free guidance dropout on class labels
            y = labels.clone()
            mask = torch.rand(y.shape, device=device) < p_drop
            y[mask] = -1  # -1 means unconditional

            # Sample random diffusion timesteps
            t = torch.randint(0, T, (imgs.size(0),), device=device).long()

            # Compute loss
            loss = get_loss(model, imgs, t, y=y, domain=domains)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.6f}")
        if (epoch+1) % 25 == 0:
          save_path = os.path.join(SAVE_DIR, f"checkpoint{epoch+1}.pth")
          save_latest_checkpoint(model, optimizer, epoch, best_loss, save_path)
          #torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"{epoch+1}_model.pth"))

        # Save best model separately
        if avg_loss < best_loss:
            best_loss = avg_loss
            # Save checkpoint
            save_checkpoint(model, optimizer, epoch, best_loss, checkpoint_path)
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))
            print(f" Saved best model at epoch {epoch+1} (Loss: {best_loss:.6f})")
