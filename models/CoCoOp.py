import torch
import torch.nn as nn
import utils
from collections import OrderedDict
import open_clip


class TextEncoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.transformer = model.transformer
        self.positional_embedding = model.positional_embedding
        self.ln_final = model.ln_final
        self.text_projection = model.text_projection
        self.dtype = model.ln_final.weight.dtype
        self.attn_mask = model.attn_mask

    def forward(self, prompts, tokenized_prompts):
        x = prompts + self.positional_embedding.to(self.dtype)
        x = self.transformer(x, attn_mask=self.attn_mask)
        x = self.ln_final(x)
        
        # pool and project
        x = x[torch.arange(x.shape[0]), tokenized_prompts.argmax(dim=-1)]

        if isinstance(self.text_projection, nn.Linear):
            x = self.text_projection(x)
        else:
            x = x @ self.text_projection

        return x
    
class PromptLearner(nn.Module):
    def __init__(self, n_ctx, classnames, model, tokenizer, device):
        super().__init__()
        n_cls = len(classnames)
        dtype = model.ln_final.weight.dtype
        ctx_dim = vis_dim = model.ln_final.weight.shape[0]      
        # vis_dim = model.visual.output_dim

        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype).to(device)
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors).to(device)

        self.meta_net = nn.Sequential(OrderedDict([
            ("linear1", nn.Linear(vis_dim, vis_dim // 16)),
            ("relu", nn.ReLU(inplace=True)),
            ("linear2", nn.Linear(vis_dim // 16, ctx_dim))
        ])).to(device)
        
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = tokenizer(prompts)  # (n_cls, n_tkn)
        with torch.no_grad():
            embedding = model.token_embedding(tokenized_prompts.to(device)).to(dtype)

        # These token vectors will be saved when in save_model(),
        # but they should be ignored in load_model() as we want to use
        # those computed using the current class names
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx :, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts  # torch.Tensor
    
    def construct_prompts(self, ctx, prefix, suffix, label=None):
        # dim0 is either batch_size (during training) or n_cls (during testing)
        # ctx: context tokens, with shape of (dim0, n_ctx, ctx_dim)
        # prefix: the sos token, with shape of (n_cls, 1, ctx_dim)
        # suffix: remaining tokens, with shape of (n_cls, *, ctx_dim)

        if label is not None:
            prefix = prefix[label]
            suffix = suffix[label]

        prompts = torch.cat(
            [
                prefix,  # (dim0, 1, dim)
                ctx,     # (dim0, n_ctx, dim)
                suffix,  # (dim0, *, dim)
            ],
            dim=1,
        )

        return prompts

    def forward(self, im_features):
        prefix = self.token_prefix
        suffix = self.token_suffix
        ctx = self.ctx                     # (n_ctx, ctx_dim)
        bias = self.meta_net(im_features)  # (batch, ctx_dim)
        bias = bias.unsqueeze(1)           # (batch, 1, ctx_dim)
        ctx = ctx.unsqueeze(0)             # (1, n_ctx, ctx_dim)
        ctx_shifted = ctx + bias           # (batch, n_ctx, ctx_dim)
        
        # Use instance-conditioned context tokens for all classes
        prompts = []
        for ctx_shifted_i in ctx_shifted:
            ctx_i = ctx_shifted_i.unsqueeze(0).expand(self.n_cls, -1, -1)
            pts_i = self.construct_prompts(ctx_i, prefix, suffix)  # (n_cls, n_tkn, ctx_dim)
            prompts.append(pts_i)
        prompts = torch.stack(prompts)
        
        return prompts
    
class CoCoOp(nn.Module):
    """
    CoCoOp model that learns to adapt prompts for each image.
    Args:
        n_ctx (int): Number of context tokens.
        img_root (str): Root directory for images.
        dataset (str): Name of the dataset.
        tgt_domain (str): Target domain within the dataset.
        clip_model (str): The CLIP model name.
        pretrained (str): Pretrained weights to use.
        device (torch.device): Device to run the model on.
    """
    def __init__(self, n_ctx, img_root, dataset, tgt_domain, clip_model, pretrained, device):
        super().__init__()
        model, _, _ = open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)
        model.eval()
        model = model.to(device=device, dtype=torch.float32)
        tokenizer = open_clip.get_tokenizer(clip_model)

        self.classnames = utils.get_classnames(img_root, dataset, tgt_domain)
        self.prompt_learner = PromptLearner(n_ctx, self.classnames, model, tokenizer, device)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts
        self.text_encoder = TextEncoder(model)
        self.logit_scale = model.logit_scale
        self.dtype = model.ln_final.weight.dtype

    def forward(self, image_features):
        tokenized_prompts = self.tokenized_prompts
        logit_scale = self.logit_scale.exp()
        prompts = self.prompt_learner(image_features)
        
        logits = []
        for pts_i, imf_i in zip(prompts, image_features):
            text_features = self.text_encoder(pts_i, tokenized_prompts)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            l_i = logit_scale * imf_i @ text_features.t()
            logits.append(l_i)
        logits = torch.stack(logits)
        
        return logits