"""Models 1-4 from the proposal (Table 2).

M1  QR image -> ResNet-18 (ImageNet-pretrained)           -> benign/malicious
M2  QR image -> ViT-S/16 (ImageNet-pretrained)            -> benign/malicious
M3  decoded payload -> char-level Transformer encoder     -> benign/malicious
M4  [image embedding ; payload embedding] -> fusion MLP   -> risk score (late fusion)
"""
from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_BACKBONES = {"resnet18": "resnet18.a1_in1k", "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k"}


class ImageEncoder(nn.Module):
    def __init__(self, arch: str = "resnet18", pretrained: bool = True):
        super().__init__()
        self.net = timm.create_model(IMAGE_BACKBONES[arch], pretrained=pretrained, num_classes=0)
        self.dim = self.net.num_features
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, H, W] in [0, 1]
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return self.net(x)


class PayloadEncoder(nn.Module):
    """Character-level Transformer over the raw decoded string; returns the CLS embedding."""

    def __init__(self, vocab_size: int = 98, max_len: int = 384, d_model: int = 128,
                 n_layers: int = 4, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.dim = d_model

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        pad = ids == 0
        h = self.tok(ids) + self.pos[:, : ids.size(1)]
        h = self.enc(h, src_key_padding_mask=pad)
        return self.norm(h[:, 0])


def _head(d_in: int, hidden: int = 256, p: float = 0.2) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(p), nn.Linear(hidden, 1))


class ImageClassifier(nn.Module):
    modality = "image"

    def __init__(self, arch="resnet18", pretrained=True):
        super().__init__()
        self.encoder = ImageEncoder(arch, pretrained)
        self.head = _head(self.encoder.dim)

    def embed(self, img, ids=None):
        return self.encoder(img)

    def forward(self, img, ids=None):
        return self.head(self.embed(img)).squeeze(-1)


class PayloadClassifier(nn.Module):
    modality = "payload"

    def __init__(self, **kw):
        super().__init__()
        self.encoder = PayloadEncoder(**kw)
        self.head = _head(self.encoder.dim)

    def embed(self, img, ids):
        return self.encoder(ids)

    def forward(self, img, ids):
        return self.head(self.embed(img, ids)).squeeze(-1)


class FusionModel(nn.Module):
    """Late fusion: project each modality to `d`, concatenate, MLP -> logit."""
    modality = "fusion"

    def __init__(self, arch="resnet18", pretrained=True, d: int = 256, payload_kw=None):
        super().__init__()
        self.img_enc = ImageEncoder(arch, pretrained)
        self.pay_enc = PayloadEncoder(**(payload_kw or {}))
        self.img_proj = nn.Sequential(nn.Linear(self.img_enc.dim, d), nn.LayerNorm(d))
        self.pay_proj = nn.Sequential(nn.Linear(self.pay_enc.dim, d), nn.LayerNorm(d))
        self.head = _head(2 * d, hidden=256, p=0.3)

    def embed(self, img, ids, drop_image=False, drop_payload=False):
        zi = self.img_proj(self.img_enc(img))
        zp = self.pay_proj(self.pay_enc(ids))
        if drop_image:
            zi = torch.zeros_like(zi)
        if drop_payload:
            zp = torch.zeros_like(zp)
        return torch.cat([zi, zp], dim=-1)

    def forward(self, img, ids, **kw):
        return self.head(self.embed(img, ids, **kw)).squeeze(-1)

    def load_pretrained_encoders(self, image_model: ImageClassifier | None,
                                 payload_model: PayloadClassifier | None) -> None:
        """Staged training (proposal §6.1): initialise from single-modality models."""
        if image_model is not None:
            self.img_enc.load_state_dict(image_model.encoder.state_dict())
        if payload_model is not None:
            self.pay_enc.load_state_dict(payload_model.encoder.state_dict())


def build_model(kind: str, pretrained: bool = True, max_len: int = 384) -> nn.Module:
    pk = {"max_len": max_len}
    if kind == "M1":
        return ImageClassifier("resnet18", pretrained)
    if kind == "M2":
        return ImageClassifier("vit_small", pretrained)
    if kind == "M3":
        return PayloadClassifier(**pk)
    if kind == "M4":
        return FusionModel("resnet18", pretrained, payload_kw=pk)
    raise ValueError(kind)


def augment(img: torch.Tensor) -> torch.Tensor:
    """Light, label-preserving image augmentation on GPU: small shift/scale/rotation, blur,
    contrast jitter, noise. No crops that remove finder patterns."""
    b = img.size(0)
    ang = (torch.rand(b, device=img.device) - 0.5) * 2 * 0.05          # +-~3 degrees
    sc = 1 + (torch.rand(b, device=img.device) - 0.5) * 0.08
    tx, ty = [(torch.rand(b, device=img.device) - 0.5) * 0.06 for _ in range(2)]
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, img.shape, align_corners=False)
    img = F.grid_sample(img, grid, padding_mode="border", align_corners=False)
    if torch.rand(1).item() < 0.3:
        img = F.avg_pool2d(img, 3, 1, 1)
    c = 1 + (torch.rand(b, 1, 1, 1, device=img.device) - 0.5) * 0.3
    img = (img - 0.5) * c + 0.5 + torch.randn_like(img) * 0.02
    return img.clamp(0, 1)
