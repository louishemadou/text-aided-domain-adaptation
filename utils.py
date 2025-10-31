import open_clip
import torch
from torchvision import datasets
import os
import numpy as np

DATASET_DOMAIN_TO_DESCR = {
    "domain_net": {
        "clipart": "clipart",
        "infograph": "infography",
        "painting": "painting",
        "quickdraw": "quickdraw",
        "real": "photo",
        "sketch": "sketch"
    },
    "office_home": {
        "art": "creative artistic image",
        "clipart": "clipart",
        "product": "amazon product image",
        "real_world": "photo"
    },
    "pacs": {
        "art_painting": "art",
        "cartoon": "cartoon",
        "photo": "real",
        "sketch": "sketch"
    },
    "vlcs": {
        "caltech101": "photo",
        "labelme": "photo",
        "voc2007": "photo",
        "sun09": "photo"
    },
    "mnist": {
        "mnist": "image",
        "mnist_m": "image",
        "mnist_dagecc": "image",
        "svhn": "image",
        "safran_mnist_test": "metal image",
        "safran_mnist_val": "metal image",
    },
    "sed_tiles": {
        "real": "infrared photography",
        "synthetic": "infrared synthetic image"
    },
    "boundings":{
        "VisDrone2019-DET-test-dev": "aerial image",
        "rtdetr_v2_r101vd_finetune2classes_visdrone_6472_VisDrone2019-DET-test-dev_inference": "aerial image",
        "rtdetr_v2_r101vd_finetune2classes_visdrone_6472_annotation_detect_lot2_rgb_20250318_DJI_Bretigny_Batiment_DJI_0167_new": "aerial image"
    }
}

DATASET_TO_DOMAINS = {dataset: list(domains.keys()) for dataset, domains in DATASET_DOMAIN_TO_DESCR.items()}

DATASET_TO_NUM_CLASSES = {
    "domain_net": 345,
    "office_home": 65,
    "pacs": 7,
    "vlcs": 5,
    "mnist": 10,
    "sed_tiles": 5,
    "boundings": 3
}

CLIP_MODEL_TO_SPACE_DIM = {
    "ViT-H-14-quickgelu_dfn5b": 1024,
    "ViT-B-16_openai": 512,
    "ViT-B-16-quickgelu_openai": 512,
    "convnext_large_d_laion2b_s26b_b102k_augreg": 768,
    "ViT-L-14-quickgelu_dfn2b": 768,
}


def get_source_domains(dataset, target_domain):
    return [domain for domain in DATASET_TO_DOMAINS[dataset] if domain != target_domain]


def idx_to_class(root, dataset_name, domain):
    class_to_idx_dict = datasets.ImageFolder(root=os.path.join(root, dataset_name, domain)).class_to_idx
    idx_to_class_dict = {v:k for (k,v) in class_to_idx_dict.items()}
    return idx_to_class_dict


def class_to_idx(root, dataset_name, domain):
    idx_to_class_dict = idx_to_class(root, dataset_name, domain)
    class_to_idx_dict = {v.lower().replace("_", " "):k for (k,v) in idx_to_class_dict.items()}
    return class_to_idx_dict


def get_classnames(root, dataset, domain):
    return [v.replace("_", " ") for v in class_to_idx(root, dataset, domain).keys()]


def get_zero_shot(root, dataset, domain, descr, clip_model, pretrained, device):
    """
    Compute zero-shot linear classification head for the given dataset and domain.
    Args:
        root (str): Root directory of the dataset.
        dataset (str): Name of the dataset.
        domain (str): Domain within the dataset.
        descr (str): Description of the style of the images.
        clip_model (str): The CLIP model name.
        pretrained (str): Pretrained weights to use.
        device (torch.device): Device to run the model on.
    Returns:
        torch.Tensor: Zero-shot classification head for the specified dataset and domain.
    """

    model, _, _ = open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)
    model.eval()
    model = model.to(device=device, dtype=torch.float32)
    tokenizer = open_clip.get_tokenizer(clip_model)

    classes = [v.replace("_", " ") for v in class_to_idx(root, dataset, domain).keys()]
    prompts = [f"a {descr} of a {cls}" for cls in classes]
    inputs = tokenizer(prompts).to(device)

    with torch.no_grad(): # Compute the text features 
        prompt_features = model.encode_text(inputs)
        prompt_features = prompt_features / prompt_features.norm(p=2, dim=-1, keepdim=True)
    prompt_features *= model.logit_scale.exp()
    return prompt_features.float()


def evaluate_LP(net, loader):
    """
    Evaluate linear probe model on the given data loader.
    Args:
        net (LinearProbe): The linear probe model to evaluate.
        loader (torch.utils.data.DataLoader): DataLoader containing CLIP features of images and their labels.
    Returns:
        float: The accuracy of the model on the evaluation data.
    """

    predictions = np.array([])
    labels = np.array([])

    with torch.no_grad():

        for emb, label in loader:
            
            emb = emb.to(next(net.parameters()).device)
            label = label.to(next(net.parameters()).device)
            emb = emb / emb.norm(dim=-1, keepdim=True)

            y_hat = net(emb)

            _, preds = torch.max(y_hat, 1)

            predictions = np.append(predictions, preds.cpu().numpy())
            labels = np.append(labels, label.cpu().numpy())

    acc = 100 * np.mean((labels == predictions).astype(float))
    return acc


def evaluate_CoOp(net, loader):
    """
    Evaluate CoOp model on the given data loader.
    Args:
        net (CoOp): The CoOp model to evaluate.
        loader (torch.utils.data.DataLoader): DataLoader containing CLIP features of images and their labels.
    Returns:
        float: The accuracy of the model on the evaluation data.
    """

    with torch.no_grad():  # Compute the prompt features once for all.
        prompts = net.prompt_learner()
        text_features = net.text_encoder(prompts, net.tokenized_prompts).float()
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    predictions = np.array([])
    labels = np.array([])

    with torch.no_grad():

        for image_features, label in loader:

            image_features = image_features.to(next(net.parameters()).device)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            label = label.to(next(net.parameters()).device)
            y_hat = net.logit_scale.exp() * image_features @ text_features.t()
            _, preds = torch.max(y_hat, 1)

            predictions = np.append(predictions, preds.cpu().numpy())
            labels = np.append(labels, label.cpu().numpy())

        
    acc = 100 * np.mean((labels == predictions).astype(float))
    return acc


def evaluate_CoCoOp(net, loader):
    """
    Evaluate CoCoOp model on the given data loader.
    Args:
        net (CoCoOp): The CoCoOp model to evaluate.
        loader (torch.utils.data.DataLoader): DataLoader containing CLIP features of images and their labels.
    Returns:
        float: The accuracy of the model on the evaluation data.
    """

    predictions = np.array([])
    labels = np.array([])

    with torch.no_grad():

        for image_features, label in loader:

            # The prompt features are adapted to each individual image. Need to process each image individually.

            for img_f, l in zip(image_features, label):
                    
                    img_f = img_f.unsqueeze(0)
                    img_f = img_f.to(next(net.parameters()).device)
                    img_f = img_f / img_f.norm(dim=-1, keepdim=True)
                    l = l.to(next(net.parameters()).device)
    
                    prompt = net.prompt_learner(img_f).squeeze()
                    text_features = net.text_encoder(prompt, net.tokenized_prompts).float()
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    
                    y_hat = net.logit_scale.exp() * img_f @ text_features.t()
                    _, pred = torch.max(y_hat, 1)
    
                    predictions = np.append(predictions, pred.cpu().numpy())
                    labels = np.append(labels, l.cpu().numpy())

    acc = 100 * np.mean((labels == predictions).astype(float))
    return acc


def evaluate(net, loader):
    """
    Evaluate the model based on its type.
    Args:
        net (torch.nn.Module): The model to evaluate (LinearProbe, CoOp, or CoCoOp).
        loader (torch.utils.data.DataLoader): DataLoader containing CLIP features of images and their labels.
    Returns:
        float: The accuracy of the model on the evaluation data.
    """
    from models import LinearProbe, CoOp, CoCoOp
    if isinstance(net, LinearProbe):
        return evaluate_LP(net, loader)
    elif isinstance(net, CoOp):
        return evaluate_CoOp(net, loader)
    elif isinstance(net, CoCoOp):
        return evaluate_CoCoOp(net, loader)
    else:
        raise ValueError("Invalid FT method")