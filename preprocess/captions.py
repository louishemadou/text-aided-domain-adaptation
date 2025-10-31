# Functions to generate captions for the text modality and compute their CLIP features

import torch
import open_clip
import tqdm
import os

TEMPLATES = [
    "a {style} of {content}"
]

def generate_caption(content, style):
    """
    Generate captions for a given content and style using predefined templates.
    Args:
        content (str): The main content to describe.
        style (str): The style in which the content is described.
    Returns:
        list: A list of generated captions.
    """
    captions = []
    for template in TEMPLATES:
        captions.append(template.format(content=content, style=style))
    return captions


def load_contents(path):
    """
    Load contents from a file, removing comments and trailing dots.
    Args:
        path (str): Path to the file containing contents.
    Returns:
        list: A list of cleaned contents.
    """
    
    with open(path, 'r') as f:
        contents = f.read().splitlines()
    # Remove every line that starts with #
    contents = [content for content in contents if not content.startswith('#')]
    # Remove the final dot
    contents = [content[:-1] if content.endswith('.') else content for content in contents]
    return contents


def apply_template(contents, style):
    """
    Apply a template to each content to generate style specific captions.
    Args:
        contents (list): List of contents to generate captions for.
        style (str): The style in which the captions are generated.
    Returns:
        list: A list of generated captions.
    """

    captions = []
    for content in contents:
        captions += generate_caption(content, style)
    return captions


def compute_caption_features(captions, clip_model, pretrained, device='cuda'):
    """
    Compute CLIP features of captions.
    Args:
        captions (list): List of captions to embed.
        clip_model (str): The CLIP model name.
        pretrained (str): Pretrained weights to use.
        device (str): Device to run the model on (default is 'cuda').
    Returns:
        torch.Tensor: caption features as a tensor.
    """
    
    model, _, _ = open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)
    model.eval()
    model = model.to(device=device, dtype=torch.float32)
    tokenizer = open_clip.get_tokenizer(clip_model)

    tokenized = tokenizer(captions).to(device)
    # compute features in batchs
    BS = 5000
    nb_batches = len(tokenized) // BS + 1
    features = []
    for iteration in tqdm.tqdm(range(0, nb_batches)):
        with torch.no_grad():
            slice = tokenized[iteration*BS:(iteration+1)*BS]
            features.append(model.encode_text(slice).cpu())

    features = torch.cat(features)
    return features

def process_captions(contents_path, style, clip_model, pretrained):
    contents = load_contents(contents_path)
    captions = apply_template(contents, style)
    text_features = compute_caption_features(captions, clip_model, pretrained)
    save_path = f"./features/{clip_model}_{pretrained}/text/text_features_{style}.pt"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(text_features, save_path)