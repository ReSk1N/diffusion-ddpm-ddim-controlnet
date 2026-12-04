import os
import sys
import json
import torch
import numpy as np
import random
import cv2
from PIL import Image
from tqdm import tqdm

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# Import ControlNet and utilities
from cldm.model import create_model, load_state_dict
from ldm.models.diffusion.ddim import DDIMSampler

def load_image(image_path):
    """Load and normalize the source image to [0,1]."""
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = image.astype(np.float32) / 255.0
    return image


def save_image(np_img, save_path):
    """Convert from [-1,1] range to [0,255] and save."""
    np_img = ((np_img + 1.0) / 2.0 * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(np_img).save(save_path)


def main():
    if len(sys.argv) != 5:
        print("Usage: python sample_controlnet.py <prompt_json> <source_folder> <output_folder> <model_ckpt>")
        sys.exit(1)

    json_path = sys.argv[1]
    source_folder = sys.argv[2]
    output_folder = sys.argv[3]
    model_ckpt = sys.argv[4]

    os.makedirs(output_folder, exist_ok=True)

    # === 1. Load testing prompts ===
    print(f"🔹 Loading prompts from {json_path}")
    with open(json_path, "rt") as f:
        data = [json.loads(line) for line in f]

    # === 2. Load model ===
    print("🔹 Loading model...")

    base_sd_ckpt = model_ckpt
    controlnet_ckpt = os.path.join(os.path.dirname(os.path.dirname(__file__)), "controlnet_only.pth")
    config_path = "stable-diffusion/models/ldm/stable-diffusion-v1/cldm_v15.yaml"  # your config file (the one you pasted earlier)

    # --- 1. Create ControlLDM model ---
    model = create_model(config_path).cpu()

    # --- 2. Load the base Stable Diffusion weights first ---
    model.load_state_dict(load_state_dict(base_sd_ckpt, location='cpu'), strict=False)

    # --- 3. Load your ControlNet-only weights ---
    control_state_dict = torch.load(controlnet_ckpt, map_location='cpu')
    missing, unexpected = model.control_model.load_state_dict(control_state_dict, strict=False)

    print("✅ ControlNet merge summary:")
    print("Missing keys:", missing)
    print("Unexpected keys:", unexpected)

    model = model.cuda()
    model.eval()

    sampler = DDIMSampler(model)

    # === 3. Inference loop ===
    for i, item in enumerate(tqdm(data, desc="Sampling")):
        prompt = item["prompt"]
        source_filename = item["source"]
        source_path = os.path.join(source_folder, source_filename)

        # Load source image
        source = load_image(source_path)
        H, W, C = source.shape

        # Convert to torch tensor
        source_tensor = torch.from_numpy(source).permute(2, 0, 1).unsqueeze(0).cuda()

        # Prepare conditioning
        cond = {"c_concat": [source_tensor], "c_crossattn": [model.get_learned_conditioning([prompt])]}
        un_cond = {"c_concat": [source_tensor * 0], "c_crossattn": [model.get_learned_conditioning([""])]}

        # Sampling parameters
        steps = 50
        guidance_scale = 9

        shape = (4, H // 8, W // 8)  # latent shape for 512x512 input

        # Run sampling
        samples, _ = sampler.sample(
            S=steps,
            conditioning=cond,
            batch_size=1,
            shape=shape,
            verbose=False,
            unconditional_guidance_scale=guidance_scale,
            unconditional_conditioning=un_cond,
            eta=0.0,
        )

        # Decode to image
        x_samples = model.decode_first_stage(samples)
        x_samples = (x_samples.cpu().numpy().transpose(0, 2, 3, 1))[0]

        # Save output
        save_path = os.path.join(output_folder, f"{i:01d}.png")
        save_image(x_samples, save_path)

    print(f"✅ Done! Results saved to: {output_folder}")


if __name__ == "__main__":
    main()