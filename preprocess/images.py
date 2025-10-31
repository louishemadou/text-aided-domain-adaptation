# Functions to generate train/test splits of images and compute their CLIP features

import torchvision
import os
import open_clip
from tqdm import tqdm
import torch
from sklearn.model_selection import train_test_split

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


@torch.no_grad()
def compute_image_features(root, dataset, domain, clip_model, pretrained, device, bs=32):
    """
    Compute CLIP image features for a given dataset and domain.
    Args:
        root (str): Root directory where the dataset is stored.
        dataset (str): Name of the dataset.
        domain (str): Domain within the dataset.
        clip_model (str): The CLIP model name.
        pretrained (str): The pretrained weights to use.
        device (torch.device): Device to run the computations on.
        bs (int): Batch size for processing images.
    """

    model, _, preprocess = open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)
    model.eval()
    model = model.to(device=device, dtype=torch.float32)
    
    if dataset == "mnist":
        print("Using custom Safran-MNIST preprocessing")
        preprocess = torchvision.transforms.Compose([
            preprocess.transforms[0],
            preprocess.transforms[1],
            preprocess.transforms[2],
            preprocess.transforms[3],
            torchvision.transforms.Normalize(mean=[0.6693179, 0.70096624, 0.6988232], std=[0.17072786, 0.1724576, 0.17135051]),
        ])

    imgfolder = torchvision.datasets.ImageFolder(os.path.join(root, dataset, domain), transform=preprocess)
    loader = torch.utils.data.DataLoader(imgfolder, batch_size=bs, num_workers=16, pin_memory=True)
   
    image_features = []
    labels = []
    for images, l in tqdm(loader):
        with torch.no_grad():
            image_features.append(model.encode_image(images.to(device)).cpu())
            labels.append(l)

    image_features = torch.vstack(image_features)
    labels = torch.cat(labels)

    train_features, test_features, train_labels, test_labels = train_test_split(image_features, labels, test_size=0.2, stratify=labels)

    save_folder = f"./features/{clip_model}_{pretrained}/image/{dataset}/{domain}"
    os.makedirs(save_folder, exist_ok=True)

    torch.save(train_features, os.path.join(save_folder, "train_features.pt"))
    torch.save(train_labels, os.path.join(save_folder, "train_labels.pt"))
    torch.save(test_features, os.path.join(save_folder, "test_features.pt"))
    torch.save(test_labels, os.path.join(save_folder, "test_labels.pt"))