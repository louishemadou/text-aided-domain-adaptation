import argparse
import torch
import data
import numpy as np
import random
import utils
import preprocess.images as images
import os

import importlib
import open_clip

importlib.reload(data)

def parse_args():
    parser = argparse.ArgumentParser(description="Compute mean similarity between image and text features.")
    parser.add_argument('--img_root', type=str, default="/data/ssa/units/stn/CASPer/data/public/", help="Root directory for images")
    parser.add_argument('--device', type=str, default="cuda:0", help="Device to use (e.g., cuda:0 or cpu)")
    parser.add_argument('--clip_model', type=str, default="ViT-B-16-quickgelu", help="CLIP model name")
    parser.add_argument('--pretrained', type=str, default="openai", help="Pretrained weights")
    parser.add_argument('--dataset', type=str, default="domain_net", help="Dataset name")
    parser.add_argument('--domains', type=str, nargs='*', default=None, help="List of domains")
    parser.add_argument('--descrs', type=str, nargs='*', default=None, help="List of descriptions")
    return parser.parse_args()

def main():
    args = parse_args()

    torch.manual_seed(1)
    np.random.seed(1)
    random.seed(1)

    model, _, _ = open_clip.create_model_and_transforms(args.clip_model, pretrained=args.pretrained)
    model.eval()
    model = model.to(device=args.device, dtype=torch.float32)
    tokenizer = open_clip.get_tokenizer(args.clip_model)

    if args.domains is not None:
        domains = args.domains
    else:
        domains = utils.DATASET_TO_DOMAINS[args.dataset]

    if args.descrs is not None:
        descrs = args.descrs
    else:
        descrs = [utils.DATASET_DOMAIN_TO_DESCR[args.dataset][domain] for domain in domains]

    for domain in domains:
        for descr in descrs:
            if not os.path.exists(f"./features/{args.clip_model}_{args.pretrained}/image/{args.dataset}/{domain}/test_features.pt"):
                print(f"Computing image features for domain = {domain}, clip model = {args.clip_model}, pretrained = {args.pretrained}")
                images.compute_image_features(args.img_root, args.dataset, domain, args.clip_model, args.pretrained, args.device)
            img_features = torch.load(f"./features/{args.clip_model}_{args.pretrained}/image/{args.dataset}/{domain}/test_features.pt").to(args.device)
            tokenized = tokenizer(descr).to(args.device)
            text_feature = model.encode_text(tokenized)
            # Normalize
            img_features = img_features / img_features.norm(dim=-1, keepdim=True)
            text_feature = text_feature / text_feature.norm(dim=-1, keepdim=True)

            # Compute similarity
            sim = ((img_features @ text_feature.T).squeeze()).mean()
            print(f"Domain: {domain}, Descr: {descr}, Similarity: {100*sim.item():.1f}")

if __name__ == "__main__":
    main()