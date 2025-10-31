import torch
import torch.nn as nn
import utils
import copy

class LinearProbe(nn.Module):
    """
    Linear probe model that initializes with zero-shot head weights.
    Args:
        input_dim (int): Dimension of the input features.
        output_dim (int): Number of classes.
        img_root (str): Root directory of the dataset images.
        dataset (str): Name of the dataset.
        tgt_domain (str): Target domain within the dataset.
        tgt_descr (str): Description of the style of the images.
        clip_model (str): The CLIP model name.
        pretrained (str): Pretrained weights to use.
        device (torch.device): Device to run the model on.
        zs_init (bool): Whether to initialize with zero-shot head weights. Default is True.
    """
    def __init__(self, input_dim, output_dim, img_root, dataset, tgt_domain, tgt_descr, clip_model, pretrained, device, zs_init=True):
        super(LinearProbe, self).__init__()
        self.clip_model = clip_model
        self.pretrained = pretrained
        self.linear = nn.Linear(input_dim, output_dim, bias=False, device=device)
        if zs_init:
            zs_head = utils.get_zero_shot(img_root, dataset, tgt_domain, tgt_descr, clip_model, pretrained, device)
            with torch.no_grad():
                self.linear.weight = nn.Parameter(copy.deepcopy(zs_head.detach()))

        self.classnames = utils.get_classnames(img_root, dataset, tgt_domain)
        
    def forward(self, img_features):
        return self.linear(img_features)