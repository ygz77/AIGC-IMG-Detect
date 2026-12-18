"""Adapted for course labels (0 real, 1 fake).

Reference: https://www.kaggle.com/code/goktani/cifake-detecting-ai-generated-images
"""
from torch import nn

from .transfer import classification_setup, load_backbone, vision_models

SHA256 = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"


def backbone(pretrained):
    models = vision_models()
    return load_backbone(models.efficientnet_b0, models.EfficientNet_B0_Weights.IMAGENET1K_V1,
                         pretrained, SHA256)


def build(cfg):
    spec = cfg["model"].copy()
    model = backbone(spec["pretrained"])
    width = spec["hidden_dim"]
    first, second = spec["dropout"]
    model.classifier = nn.Sequential(
        nn.Dropout(first),
        nn.Linear(model.classifier[-1].in_features, width),
        nn.ReLU(inplace=True),
        nn.Dropout(second),
        nn.Linear(width, 2),
    )
    return classification_setup(model, cfg)
