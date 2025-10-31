import torch
import torch.nn as nn
import utils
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
        # print (model.ln_final.weight.shape)
        dtype = model.ln_final.weight.dtype
        ctx_dim = model.ln_final.weight.shape[0]

        ctx_vectors = torch.empty(n_ctx, ctx_dim, dtype=dtype).to(device)
        nn.init.normal_(ctx_vectors, std=0.02)
        prompt_prefix = " ".join(["X"] * n_ctx)

        self.ctx = nn.Parameter(ctx_vectors)  # to be optimized

        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        # tokenized_prompts = torch.cat([tokenizer(p) for p in prompts])

        tokenized_prompts = tokenizer(prompts)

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

    def forward(self):
        ctx = self.ctx

        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                ctx,     # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )
        return prompts

class CoOp(nn.Module):
    """
    CoOp model for prompt-based learning with CLIP.
    Args:
        n_ctx (int): Number of context tokens.
        img_root (str): Root directory of the images.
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
        self.device = device

    def forward(self, image_features):

        prompts = self.prompt_learner().to(self.device)
        tokenized_prompts = self.tokenized_prompts.to(self.device)
        text_features = self.text_encoder(prompts, tokenized_prompts).float()

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        return logits