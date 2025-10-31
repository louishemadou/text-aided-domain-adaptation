import argparse
import os
import numpy as np
import torch.nn as nn
import torch
import random
import copy

import itertools

import utils
import preprocess.captions as captions
import preprocess.images as images
import models
import models.f_theta as f_theta
import data

def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune CLIP models with text-aided domain adaptation."
    )
    parser.add_argument('--img_root', type=str, default="/data/ssa/units/stn/CASPer/data/public/",
                        help='Root directory for images.')
    parser.add_argument('--output_dir', type=str, default="exp",
                        help='Directory to save logs and outputs.')
    parser.add_argument('--dataset', type=str, required=True,
                        help='Dataset name (required).')
    parser.add_argument('--tgt_domains', type=str, nargs='*',
                        help='Target domain(s) (space separated).')
    parser.add_argument('--src_domains', type=str, nargs='*',
                        help='Source domain(s) (space separated).')

    parser.add_argument('--adapt', action='store_true',
                        help='Enable adaptation using augmentation functions.')
    parser.add_argument('--f_theta_structure', type=str, default="rotation",
                        help='Structure of f_theta (default: rotation).')
    parser.add_argument('--force_retrain', action='store_true',
                        help='Force retraining of f_theta (set flag to enable).')
    parser.add_argument('--tada_star', action='store_true',
                        help='Enable TADA* mode (use all styles in styles.txt).')

    parser.add_argument('--clip_model', type=str, default="ViT-B-16-quickgelu",
                        help='CLIP model variant (default: ViT-B-16-quickgelu).')
    parser.add_argument('--pretrained', type=str, default="openai",
                        help='Pretrained weights to use (default: openai).')
    parser.add_argument('--device', type=str, default="cuda:0",
                        help='Device to use for computation (default: cuda:0).')

    parser.add_argument('--lr', type=float, default=1e-2,
                        help='Learning rate (default: 1e-2).')
    parser.add_argument('--wd', type=float, default=1e-4,
                        help='Weight decay (default: 1e-4).')
    parser.add_argument('--num_iterations', type=int, default=3000,
                        help='Number of training iterations (default: 3000).')
    parser.add_argument('--val_interval', type=int, default=500,
                        help='Validation interval (default: 500).')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size (default: 256).')
    parser.add_argument('--FT_method', type=str, default="LP",
                        help='Fine-tuning method: LP, CoOp, or CoCoOp (default: LP).')
    parser.add_argument('--wise', action='store_true',
                        help='Enable WiSE-FT evaluation (only with LP, set flag to enable).')
    parser.add_argument('--seed', type=int, default=1,
                        help='Random seed (default: 1).')
    args = parser.parse_args()
    return args


args = parse_args()

os.makedirs(os.path.join("logs", args.output_dir), exist_ok=True)
torch.manual_seed(args.seed)

if args.src_domains is None:
    assert args.tgt_domains is not None
    args.src_domains = [dom for dom in utils.DATASET_TO_DOMAINS[args.dataset] if dom not in args.tgt_domains]

if args.tgt_domains is None:
    assert args.src_domains is not None
    args.tgt_domains = [dom for dom in utils.DATASET_TO_DOMAINS[args.dataset] if dom not in args.src_domains]

args.src_descriptions = [utils.DATASET_DOMAIN_TO_DESCR[args.dataset][src_dom] for src_dom in args.src_domains]
args.tgt_descriptions = [utils.DATASET_DOMAIN_TO_DESCR[args.dataset][tgt_dom] for tgt_dom in args.tgt_domains]
original_tgt_descriptions = args.tgt_descriptions

if args.tada_star:
    with open("./captions/styles.txt", "r") as f:
        args.tgt_descriptions = [line.strip() for line in f.readlines()]

content_file = "./captions/contents.txt"

# 1) Compute text features if necessary

# 1.1) Source domains

for src_descr in args.src_descriptions:
    if not os.path.exists(f"./features/{args.clip_model}_{args.pretrained}/text/text_features_{src_descr}.pt"):
        print(f"Computing text features for style = {src_descr}, clip model = {args.clip_model}, pretrained = {args.pretrained}")
        captions.process_captions(content_file, src_descr, args.clip_model, args.pretrained)

# 1.2) Target domain

for tgt_descr in args.tgt_descriptions:
    if not os.path.exists(f"./features/{args.clip_model}_{args.pretrained}/text/text_features_{tgt_descr}.pt"):
        print(f"Computing text features for style = {tgt_descr}, clip model = {args.clip_model}, pretrained = {args.pretrained}")
        captions.process_captions(content_file, tgt_descr, args.clip_model, args.pretrained)

# 2) Compute image features if necessary

# 2.1) Source domains

for src_dom in args.src_domains:
    if not os.path.exists(f"./features/{args.clip_model}_{args.pretrained}/image/{args.dataset}/{src_dom}/train_features.pt"):
        print(f"Computing image features for domain = {src_dom}, clip model = {args.clip_model}, pretrained = {args.pretrained}")
        images.compute_image_features(args.img_root, args.dataset, src_dom, args.clip_model, args.pretrained, args.device)

# 2.2) Target domain

for tgt_dom in args.tgt_domains:
    if not os.path.exists(f"./features/{args.clip_model}_{args.pretrained}/image/{args.dataset}/{tgt_dom}/train_features.pt"):
        print(f"Computing image features for domain = {tgt_dom}, clip model = {args.clip_model}, pretrained = {args.pretrained}")
        images.compute_image_features(args.img_root, args.dataset, tgt_dom, args.clip_model, args.pretrained, args.device)

# 3) Compute f_theta if necessary and augment source features

if args.adapt:
    for (src_descr, tgt_descr) in itertools.product(args.src_descriptions, args.tgt_descriptions):
        if not os.path.exists(os.path.join(f"./f_theta/{args.f_theta_structure}/{args.clip_model}_{args.pretrained}/{src_descr}_to_{tgt_descr}_prompts.pth")) or args.force_retrain:
            print(f"Computing f_theta for style = {src_descr} to style = {tgt_descr}, f_theta structure = {args.f_theta_structure}, clip model = {args.clip_model}, pretrained = {args.pretrained}")
            f_theta.train_f_theta(args.f_theta_structure, args.clip_model, args.pretrained, src_descr, tgt_descr)

# 4) Load data

# 4.1) Source data. If necessary, adapt with f_theta

trains_ds = []
train_dataset = data.FeatureDataset(args.clip_model, args.pretrained, args.dataset, args.src_domains[0], "train")

if args.adapt:
    f_augs = []
    for tgt_descr in args.tgt_descriptions:
        f_theta_path = os.path.join(f"./f_theta/{args.f_theta_structure}/{args.clip_model}_{args.pretrained}/{src_descr}_to_{tgt_descr}_prompts.pth")
        f_aug = f_theta.load_f_theta(args.clip_model, args.pretrained, f_theta_path).to(args.device)
        f_augs.append(f_aug)
    train_dataset.adapt(f_augs, args.device, inplace=True)
trains_ds.append(train_dataset)

train_ds = data.ConcatDataset(trains_ds, equalize=True) # Sample source data uniformely with respect to domain
vals_ds = [data.FeatureDataset(args.clip_model, args.pretrained, args.dataset, src_dom, "test") for src_dom in args.src_domains]

train = zip(data.InfiniteDataLoader(train_ds, None, args.batch_size, num_workers=0))
vals = [torch.utils.data.DataLoader(val_ds, batch_size=1024, shuffle=False, drop_last=False) for val_ds in vals_ds]

# 4.2) Target data

tests_ds = {tgt_domain: data.FeatureDataset(args.clip_model, args.pretrained, args.dataset, tgt_domain, "train+test") for tgt_domain in args.tgt_domains}
tests = {tgt_domain: torch.utils.data.DataLoader(test_ds, batch_size=1024, shuffle=False, drop_last=False) for tgt_domain, test_ds in tests_ds.items()}

# 5) Fine tune CLIP

# 5.1) Initialize net

# For WiSE robust fine tuning
if len(args.tgt_domains) == 1: # Initialize ZS with the target domain description
    zs_net = models.LinearProbe(utils.CLIP_MODEL_TO_SPACE_DIM[f"{args.clip_model}_{args.pretrained}"], utils.DATASET_TO_NUM_CLASSES[args.dataset], args.img_root, args.dataset, args.tgt_domains[0], original_tgt_descriptions[0], args.clip_model, args.pretrained, args.device)
else: # Initialize ZS with a generic domain description, i.e. "photo"
    zs_net = models.LinearProbe(utils.CLIP_MODEL_TO_SPACE_DIM[f"{args.clip_model}_{args.pretrained}"], utils.DATASET_TO_NUM_CLASSES[args.dataset], args.img_root, args.dataset, args.tgt_domains[0], "photo", args.clip_model, args.pretrained, args.device)

# Actual model to fine tune. .forward() call takes CLIP image features.
if args.FT_method == "LP":
    net = copy.deepcopy(zs_net)

elif args.FT_method == "CoOp":
    net = models.CoOp(4, args.img_root, args.dataset, args.tgt_domains[0], args.clip_model, args.pretrained, args.device)
    for name, param in net.named_parameters():
        if "prompt_learner" not in name:
            param.requires_grad_(False)
elif args.FT_method == "CoCoOp":
    torch.manual_seed(args.seed)
    net = models.CoCoOp(4, args.img_root, args.dataset, args.tgt_domains[0], args.clip_model, args.pretrained, args.device)
    for name, param in net.named_parameters():
        if "prompt_learner" not in name:
            param.requires_grad_(False)
else:
    raise ValueError(f"Unknown FT method {args.FT_method}")

# 5.2) Train

optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
criterion = nn.CrossEntropyLoss()

val_accs = []
test_accs = []
test_accs_WiSE = []
best_val_acc = 0

for iteration in range(0, args.num_iterations+1):
    
    if iteration % args.val_interval == 0:
        net.eval()
        
        # Evaluate without WiSE
        # average val acc across src domains
        val_acc = np.mean([utils.evaluate(net, val) for val in vals])
        val_accs.append(val_acc)
        
        test_acc = {tgt_domain: utils.evaluate(net, test) for tgt_domain, test in tests.items()}
        test_accs.append(test_acc)

        if args.wise:
            # Evaluate with WiSE (alpha = 0.5)
            weights_WiSE = {key: 0.5 * net.state_dict()[key] + 0.5 * zs_net.state_dict()[key] for key in net.state_dict().keys()}
            net_WiSE = copy.deepcopy(zs_net)
            net_WiSE.load_state_dict(weights_WiSE)
            test_acc_WiSE = {tgt_domain: utils.evaluate(net_WiSE, test) for tgt_domain, test in tests.items()}
        else:
            test_acc_WiSE = {tgt_domain: 0 for tgt_domain in args.tgt_domains}
        test_accs_WiSE.append(test_acc_WiSE)

        mean_test_acc = np.mean(list(test_acc.values()))
        mean_test_acc_WiSE = np.mean(list(test_acc_WiSE.values()))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = mean_test_acc
            best_test_acc_WiSE = mean_test_acc_WiSE
            torch.save(net.state_dict(), f"logs/{args.output_dir}/best_model.pt")

        print(f"Iteration {iteration} / {args.num_iterations}, val = {val_acc:.2f} (test = {mean_test_acc:.2f}, test+WiSE = {mean_test_acc_WiSE:.2f}, (best val = {best_val_acc:.2f} / test = {best_test_acc:.2f} / test+WiSE = {best_test_acc_WiSE:.2f} /)")
    
    net.train()
    img_features, labels = next(train)[0]
    optimizer.zero_grad()

    img_features = img_features.to(args.device)
    labels = labels.to(args.device)
    img_features = img_features / img_features.norm(dim=-1, keepdim=True)
    y_hat = net(img_features)

    loss = criterion(y_hat, labels)
    loss.backward()
    optimizer.step()

# 6) Save results

results = {
    "val_accs": val_accs,
    "test_accs": test_accs,
    "test_accs_WiSE": test_accs_WiSE,
}

torch.save(results, f"logs/{args.output_dir}/results.pt")