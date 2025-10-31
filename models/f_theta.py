import torch
import torch.nn as nn
import utils
import os


def train_linear_f_theta(clip_model, pretrained, src_descr, tgt_descr):
    """
    Train a linear transformation f_theta to map source text features to target text features.
    Solve using least squares closed form solution. Save the trained model to a specified path.
    Args:
        clip_model (str): The CLIP model name.
        pretrained (str): The pretrained weights to use.
        src_descr (str): Description of the source domain.
        tgt_descr (str): Description of the target domain.
    """

    src = torch.load(f"./features/{clip_model}_{pretrained}/text/text_features_{src_descr}.pt").float()
    tgt = torch.load(f"./features/{clip_model}_{pretrained}/text/text_features_{tgt_descr}.pt").float()

    src = src / src.norm(dim=-1, keepdim=True)
    tgt = tgt / tgt.norm(dim=-1, keepdim=True)

    W = (torch.linalg.lstsq(src, tgt).solution).T

    f_aug = torch.nn.Linear(utils.CLIP_MODEL_TO_SPACE_DIM[f"{clip_model}_{pretrained}"], utils.CLIP_MODEL_TO_SPACE_DIM[f"{clip_model}_{pretrained}"], bias=False)

    with torch.no_grad():
        f_aug.weight = nn.Parameter(W)
    save_path = os.path.join(f"./f_theta/linear/{clip_model}_{pretrained}/{src_descr}_to_{tgt_descr}_prompts.pth")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(f_aug.state_dict(), save_path)


def train_rotation_f_theta(clip_model, pretrained, src_descr, tgt_descr):
    """
    Train a rotation transformation f_theta to map source text features to target text features.
    Solve using Kabsch algorithm. Save the trained model to a specified path.
    Args:
        clip_model (str): The CLIP model name.
        pretrained (str): The pretrained weights to use.
        src_descr (str): Description of the source domain.
        tgt_descr (str): Description of the target domain.
    """

    src = torch.load(f"./features/{clip_model}_{pretrained}/text/text_features_{src_descr}.pt").float()
    tgt = torch.load(f"./features/{clip_model}_{pretrained}/text/text_features_{tgt_descr}.pt").float()

    src = src / src.norm(dim=-1, keepdim=True)
    tgt = tgt / tgt.norm(dim=-1, keepdim=True)

    U, _, Vh = torch.linalg.svd(src.T @ tgt) # Kabsch algorithm
    d = torch.sign(torch.linalg.det(Vh.T @ U.T))
    diag = torch.eye(utils.CLIP_MODEL_TO_SPACE_DIM[f"{clip_model}_{pretrained}"])
    diag[-1, -1] = d
    R = Vh.T @ diag @ U.T

    f_aug = torch.nn.Linear(utils.CLIP_MODEL_TO_SPACE_DIM[f"{clip_model}_{pretrained}"], utils.CLIP_MODEL_TO_SPACE_DIM[f"{clip_model}_{pretrained}"], bias=False)

    with torch.no_grad():
        f_aug.weight = nn.Parameter(R)
    save_path = os.path.join(f"./f_theta/rotation/{clip_model}_{pretrained}/{src_descr}_to_{tgt_descr}_prompts.pth")

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(f_aug.state_dict(), save_path)


def train_f_theta(f_theta_structure, clip_model, pretrained, src_descr, tgt_descr):
    """
    Train a transformation based on the specified structure.
    Args:
        f_theta_structure (str): The structure of the f_theta transformation ('linear' or 'rotation').
        clip_model (str): The CLIP model name.
        pretrained (str): The pretrained weights to use.
        src_descr (str): Description of the source domain.
        tgt_descr (str): Description of the target domain.
    """

    if f_theta_structure == "linear":
        train_linear_f_theta(clip_model, pretrained, src_descr, tgt_descr)
    elif f_theta_structure == "rotation":
        train_rotation_f_theta(clip_model, pretrained, src_descr, tgt_descr)
    else:
        raise ValueError(f"Invalid f_theta_structure: {f_theta_structure}")


def load_f_theta(clip_model, pretrained, f_theta_path):
    """
    Load the trained f_theta transformation from the specified path.
    Args:
        clip_model (str): The CLIP model name.
        pretrained (str): The pretrained weights to use.
        f_theta_path (str): Path to the trained f_theta model.
    Returns:
        f_aug (nn.Linear): The loaded transformation model.
    """

    space_dim = utils.CLIP_MODEL_TO_SPACE_DIM[f"{clip_model}_{pretrained}"]
    f_aug = nn.Linear(space_dim, space_dim, bias=False)
    f_aug.load_state_dict(torch.load(f_theta_path))
    return f_aug