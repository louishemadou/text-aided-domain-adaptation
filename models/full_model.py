import torch.nn as nn
import open_clip


class FullModel(nn.Module):
    def __init__(self, clip_model, pretrained, predictor):
        super(FullModel, self).__init__()
        self.clip_model, _, _ = open_clip.create_model_and_transforms(clip_model, pretrained=pretrained)
        self.clip_model.eval()
        self.predictor = predictor

    def forward(self, images):
        img_features = self.clip_model.encode_image(images)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        return self.predictor(img_features)