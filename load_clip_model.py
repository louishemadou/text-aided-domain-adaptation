import open_clip
import torch
import argparse
from PIL import Image
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check if you can load correctly CLIP models and show latent space size"
    )
    parser.add_argument('--clip_model', type=str, default="ViT-B-16-quickgelu",
                        help='CLIP model variant (default: ViT-B-16-quickgelu).')
    parser.add_argument('--pretrained', type=str, default="openai",
                        help='Pretrained weights to use (default: openai).')
    parser.add_argument('--device', type=str, default="cuda:0",
                        help='Device to use for computation (default: cuda:0).')
    args = parser.parse_args()
    return args


args = parse_args()

model, _, preprocess = open_clip.create_model_and_transforms(
    args.clip_model,
    pretrained=args.pretrained
)
model.eval()
model = model.to(device=args.device, dtype=torch.float32)

fake_img = Image.fromarray(
    (np.random.rand(224, 224, 3) * 255).astype(np.uint8)
)
img_tensor = preprocess(fake_img).unsqueeze(0).to(args.device)
with torch.no_grad():
    feature = model.encode_image(img_tensor)

print(f"CLIP model {args.clip_model} pretrained on {args.pretrained} has been successfully loaded")
print(f"Latent space size : {feature.shape[1]}")