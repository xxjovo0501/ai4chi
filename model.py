"""Pose action recognition model.

Architecture:

    keypoints (B, T, K=133, 2)
        -> Linear(2, d_spatial)                                 (B, T, K, d_s)
        -> reshape                                              (B*T, K, d_s)
        -> + learnable per-keypoint PE  +  sin/cos PE from xy   (B*T, K, d_s)
        -> Spatial TransformerEncoder                           (B*T, K, d_s)
        -> flatten + MLP project to d_temporal                  (B,   T, d_t)
        -> prepend learnable [CLS]  +  learnable temporal PE    (B,   T+1, d_t)
        -> Temporal TransformerEncoder (key_padding_mask)       (B,   T+1, d_t)
        -> take CLS row + LayerNorm + Linear -> num_classes     (B, num_classes)

Train one model per camera view; vote at inference time across the four views.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def _sincos_xy_pe(coords_norm: torch.Tensor, d_model: int) -> torch.Tensor:
    """2D sin/cos positional encoding from continuous (x, y) in [0, 1].

    Splits ``d_model`` evenly: half encodes x, half encodes y. Each half
    further splits sin/cos pairs across frequency bands (standard Transformer
    PE recipe, but driven by a continuous coordinate instead of an index).

    Args:
        coords_norm: ``(..., 2)`` tensor with x in [..., 0] and y in [..., 1].
        d_model: feature dimension to fill. Must be a multiple of 4 so that
            (x|y) x (sin|cos) all get equal share.

    Returns:
        ``(..., d_model)`` PE tensor, same dtype/device as ``coords_norm``.
    """
    if d_model % 4 != 0:
        raise ValueError(
            f"sincos 2D PE needs d_model divisible by 4, got {d_model}"
        )
    half = d_model // 2
    quarter = d_model // 4

    device = coords_norm.device
    dtype = coords_norm.dtype

    div_term = torch.exp(
        torch.arange(0, half, 2, device=device, dtype=dtype)
        * (-math.log(10000.0) / half)
    )

    x = coords_norm[..., 0:1]
    y = coords_norm[..., 1:2]

    pe = torch.zeros(*coords_norm.shape[:-1], d_model, device=device, dtype=dtype)
    pe[..., 0:quarter] = torch.sin(x * div_term)
    pe[..., quarter:half] = torch.cos(x * div_term)
    pe[..., half : half + quarter] = torch.sin(y * div_term)
    pe[..., half + quarter :] = torch.cos(y * div_term)
    return pe


class PoseActionTransformer(nn.Module):
    """Spatial + temporal transformer over per-frame 2D keypoints."""

    def __init__(
        self,
        num_keypoints: int = 133,
        in_dim: int = 2,
        num_classes: int = 1,
        seq_len: int = 32,
        d_spatial: int = 64,
        n_heads_s: int = 4,
        n_layers_s: int = 2,
        d_temporal: int = 256,
        n_heads_t: int = 4,
        n_layers_t: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        image_size: tuple[int, int] = (1920, 1080),
    ) -> None:
        super().__init__()
        if d_spatial % 4 != 0:
            raise ValueError("d_spatial must be divisible by 4 for sincos 2D PE")
        if d_spatial % n_heads_s != 0:
            raise ValueError("d_spatial must be divisible by n_heads_s")
        if d_temporal % n_heads_t != 0:
            raise ValueError("d_temporal must be divisible by n_heads_t")

        self.num_keypoints = num_keypoints
        self.in_dim = in_dim
        self.num_classes = num_classes
        self.seq_len = seq_len
        self.d_spatial = d_spatial
        self.d_temporal = d_temporal
        self.register_buffer(
            "image_size",
            torch.tensor(image_size, dtype=torch.float32),
            persistent=False,
        )

        self.kp_proj = nn.Linear(in_dim, d_spatial)
        self.spatial_pe = nn.Parameter(torch.zeros(1, num_keypoints, d_spatial))
        nn.init.trunc_normal_(self.spatial_pe, std=0.02)

        spatial_layer = nn.TransformerEncoderLayer(
            d_model=d_spatial,
            nhead=n_heads_s,
            dim_feedforward=int(d_spatial * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.spatial_encoder = nn.TransformerEncoder(spatial_layer, num_layers=n_layers_s)
        self.spatial_norm = nn.LayerNorm(d_spatial)

        self.temporal_proj = nn.Sequential(
            nn.Linear(num_keypoints * d_spatial, d_temporal),
            nn.GELU(),
            nn.LayerNorm(d_temporal),
            nn.Dropout(dropout),
        )

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_temporal))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.temporal_pe = nn.Parameter(torch.zeros(1, seq_len + 1, d_temporal))
        nn.init.trunc_normal_(self.temporal_pe, std=0.02)

        temporal_layer = nn.TransformerEncoderLayer(
            d_model=d_temporal,
            nhead=n_heads_t,
            dim_feedforward=int(d_temporal * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(temporal_layer, num_layers=n_layers_t)

        self.head = nn.Sequential(
            nn.LayerNorm(d_temporal),
            nn.Linear(d_temporal, num_classes),
        )

    def forward(
        self,
        keypoints: torch.Tensor,
        valid: torch.Tensor | None = None,
        image_size: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            keypoints: ``(B, T, K, 2)`` float pixel coordinates.
            valid:     optional ``(B, T)`` bool mask. ``False`` frames are
                       padded/missing and will be masked out of the temporal
                       attention.
            image_size: optional ``(B, 2)`` or ``(2,)`` tensor giving (W, H)
                        per sample for normalising xy before sin/cos PE. If
                        ``None``, falls back to the constructor default.

        Returns:
            ``(B, num_classes)`` logits.
        """
        if keypoints.dim() != 4 or keypoints.shape[-1] != self.in_dim:
            raise ValueError(
                f"expected keypoints of shape (B, T, K, {self.in_dim}), "
                f"got {tuple(keypoints.shape)}"
            )
        b, t, k, _ = keypoints.shape
        if k != self.num_keypoints:
            raise ValueError(
                f"expected K={self.num_keypoints}, got {k}"
            )
        if t > self.seq_len:
            raise ValueError(
                f"input has T={t} frames but model was built with seq_len={self.seq_len}"
            )

        if image_size is None:
            wh = self.image_size.to(keypoints.dtype)
        else:
            wh = image_size.to(device=keypoints.device, dtype=keypoints.dtype)
        if wh.dim() == 1:
            wh = wh.view(1, 1, 1, 2)
        elif wh.dim() == 2:
            wh = wh.view(b, 1, 1, 2)
        else:
            raise ValueError(f"image_size must be (2,) or (B, 2), got {tuple(wh.shape)}")
        coords_norm = keypoints / wh.clamp(min=1.0)

        x = self.kp_proj(keypoints)

        sincos_pe = _sincos_xy_pe(coords_norm, self.d_spatial)
        x = x + self.spatial_pe + sincos_pe

        x = x.reshape(b * t, k, self.d_spatial)
        x = self.spatial_encoder(x)
        x = self.spatial_norm(x)

        x = x.reshape(b, t, k * self.d_spatial)
        x = self.temporal_proj(x)

        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.temporal_pe[:, : t + 1]

        if valid is not None:
            if valid.shape != (b, t):
                raise ValueError(
                    f"valid mask must have shape (B, T)=({b}, {t}), got {tuple(valid.shape)}"
                )
            cls_keep = torch.ones(b, 1, dtype=torch.bool, device=valid.device)
            keep = torch.cat([cls_keep, valid.bool()], dim=1)
            key_padding_mask = ~keep
        else:
            key_padding_mask = None

        x = self.temporal_encoder(x, src_key_padding_mask=key_padding_mask)

        cls_out = x[:, 0]
        return self.head(cls_out)


__all__ = ["PoseActionTransformer"]
