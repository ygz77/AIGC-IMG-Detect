from . import efficientnet_b0, convnext_tiny, vit_small

MODELS = {
    "efficientnet_b0": efficientnet_b0.build,
    "convnext_tiny": convnext_tiny.build,
    "vit_small": vit_small.build,
}
