"""ViT-Small/16 for 0=Real, 1=Fake. Keep timm parameter names for strict loading.

Reference: https://github.com/rizalfanex/AG-EfficientViT/blob/main/models/vit_baseline.py
Weights: https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k
"""
import hashlib

import torch
from torch import nn
from torch.nn import functional as F

from .transfer import WEIGHTS, classification_setup, vision_models


SHA256 = "ce9fa8810cf4519ba5b3935853c5a22d67a5ea291e2c64f213610ac0afb5d632"
URL = "https://modelscope.cn/models/timm/vit_small_patch16_224.augreg_in21k_ft_in1k/resolve/master/pytorch_model.bin"


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(batch, tokens, dim))


class DropPath(nn.Module):
    """Stochastic depth per sample (parameter-free, preserves state_dict keys)."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep) / keep
        return x * mask


class Block(nn.Module):
    def __init__(self, dim, heads, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential()
        self.mlp.add_module("fc1", nn.Linear(dim, 4 * dim))
        self.mlp.add_module("act", nn.GELU())
        self.mlp.add_module("fc2", nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class ViTSmall(nn.Module):
    def __init__(self, num_classes=2, dim=384, heads=6, drop_path=0.0):
        super().__init__()
        self.patch_embed = nn.Sequential()
        self.patch_embed.add_module("proj", nn.Conv2d(3, dim, kernel_size=16, stride=16))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.empty(1, 197, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        dpr = [x.item() for x in torch.linspace(0, drop_path, 12)] if drop_path > 0.0 else [0.0] * 12
        self.blocks = nn.Sequential(*(Block(dim, heads=heads, drop_path=dpr[i]) for i in range(12)))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, num_classes)

    def forward_features(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat((cls, x), dim=1) + self.pos_embed
        return self.norm(self.blocks(x)[:, 0])

    def forward(self, x):
        return self.head(self.forward_features(x))


class ReferenceTransform:
    """Build lazily so Windows DataLoader workers also use the PyAV import guard."""

    def __init__(self, data, training):
        self.data = data
        self.training = training
        self.pipeline = None

    def __call__(self, image):
        if self.pipeline is None:
            vision_models()
            from torchvision import transforms as T

            data = self.data
            size = data["image_size"]
            steps = [T.ToPILImage(), T.Resize((size, size))]
            if self.training:
                jitter = data["color_jitter"].copy()
                p = jitter.pop("p")
                steps.extend([
                    T.RandomHorizontalFlip(p=data["horizontal_flip"]),
                    T.RandomApply([T.ColorJitter(**jitter)], p=p),
                ])
            steps.extend([T.ToTensor(), T.Normalize(data["mean"], data["std"])])
            self.pipeline = T.Compose(steps)
        return self.pipeline(image)


def build(cfg, *, dim=384, heads=6, digest=SHA256, url=URL, filename="vit_small_patch16_224-ce9fa881.bin"):
    if cfg["data"]["image_size"] != 224:
        raise ValueError("ViT/16 的位置编码要求 image_size 为 224")
    pretrained = cfg["model"]["pretrained"]
    drop_path = float(cfg["model"].get("drop_path", 0.0))
    model = ViTSmall(num_classes=1000 if pretrained else 2, dim=dim, heads=heads, drop_path=drop_path)
    if pretrained:
        path = WEIGHTS / filename
        if not path.exists():
            WEIGHTS.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"ViT 权重校验失败：{path}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.head = nn.Linear(model.head.in_features, 2)
    setup = classification_setup(model, cfg)
    if cfg["data"].get("reference_transforms"):
        nn.init.trunc_normal_(model.head.weight, std=0.02)
        nn.init.zeros_(model.head.bias)
        setup.train_transform = ReferenceTransform(cfg["data"], True)
        setup.eval_transform = ReferenceTransform(cfg["data"], False)
    return setup
